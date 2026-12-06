"""Tasks of one launch, in one process: each thread plays a task (its own layout and call counter)."""
import os
import threading
import time
import uuid

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from essos import tasks
from essos.coils import Coils, Curves
from essos.dynamics import Tracing
from essos.fields import BiotSavart


class PerThread(threading.local):
    me = None

    def __init__(self):
        self.state = {"call": 0, "alone": False, "tag": None, "t0": None}
    __getitem__ = lambda self, key: self.state[key]  # noqa: E731
    __setitem__ = lambda self, key, value: self.state.__setitem__(key, value)  # noqa: E731


@pytest.fixture
def launch(tmp_path, monkeypatch):
    """Run ``function(rank)`` as 2 tasks in threads and return what each returns."""
    local, key = PerThread(), uuid.uuid4().hex
    monkeypatch.setattr(tasks, "_state", local)
    monkeypatch.setattr(tasks, "layout", lambda environ=None: (local.me, 2, local.me, 2, key) if local.me is not None
                        else (0, 1, 0, 1, None))
    monkeypatch.setattr(tasks.atexit, "register", lambda *a: None)
    monkeypatch.setenv("ESSOS_TASK_DIR", str(tmp_path))

    def run(function):
        results = [None, None]

        def body(rank):
            local.me = rank
            results[rank] = function(rank)
        threads = [threading.Thread(target=body, args=(r,)) for r in range(2)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        return results
    return run


def test_layout_reads_the_launcher_and_nothing_in_a_batch_shell():
    srun = {"SLURM_STEP_NUM_TASKS": "6", "SLURM_PROCID": "4", "SLURM_LOCALID": "1", "SLURM_NODEID": "1",
            "SLURM_STEP_TASKS_PER_NODE": "4,2", "SLURM_JOB_ID": "7", "SLURM_STEP_ID": "2"}
    mpirun = {"OMPI_COMM_WORLD_SIZE": "4", "OMPI_COMM_WORLD_RANK": "3", "OMPI_COMM_WORLD_LOCAL_RANK": "1",
              "OMPI_COMM_WORLD_LOCAL_SIZE": "2", "PMIX_NAMESPACE": "ns"}
    assert tasks.layout(srun) == (4, 6, 1, 2, "7.2")
    assert tasks.layout({**srun, "SLURM_STEP_TASKS_PER_NODE": "3(x2)", "SLURM_NODEID": "0"})[3] == 3
    assert tasks.layout(mpirun) == (3, 4, 1, 2, "ns")
    assert tasks.layout({**srun, **mpirun})[4] == "ns"
    assert tasks.layout({k: v for k, v in mpirun.items() if k != "PMIX_NAMESPACE"}) == (0, 1, 0, 1, None)  # unnamed launch
    assert tasks.layout({"SLURM_NTASKS": "4"}) == (0, 1, 0, 1, None)  # the batch shell of an allocation
    assert tasks.layout({**srun, "ESSOS_TASKS": "1"}) == (0, 1, 0, 1, None)
    assert tasks.rank() == 0


SCALE = 2.0


def _make(scale):
    return lambda x: x * scale * SCALE


def test_digest_tells_apart_what_a_call_depends_on():
    base = {"a": jnp.arange(3.0), "key": jax.random.key(0), "f": _make(1.0), "s": {1, 2},
            "o": type("O", (), {"v": (1, "x")})()}
    same = {**base, "a": jnp.arange(3.0), "key": jax.random.key(0), "f": _make(1.0)}
    assert tasks.digest(base) == tasks.digest(same)
    assert tasks.digest(base) != tasks.digest({**base, "a": jnp.arange(3.0) + 1e-12})
    assert tasks.digest(base) != tasks.digest({**base, "key": jax.random.key(1)})
    assert tasks.digest(base) != tasks.digest({**base, "s": {1, 3}})
    assert tasks.digest(base) != tasks.digest({**base, "f": _make(2.0)})  # a closure cell
    before = tasks.digest(base)
    globals()["SCALE"] = 3.0  # a data global the function names
    assert before != tasks.digest(base)
    assert tasks.digest(lambda x: x + 1) != tasks.digest(lambda x: x + 2)
    assert tasks.digest(object()) != tasks.digest(object())  # an address: unequal, which only costs speed
    assert tasks.digest((1, 12)) != tasks.digest((11, 2))
    o = type("O", (), {"v": 1.0, "check": lambda self, t: t > self.v})
    a, b = o(), o()
    b.v = 2.0
    assert tasks.digest(a.check) != tasks.digest(b.check)  # a bound method counts its object
    assert tasks.digest([a, a]) != tasks.digest([a])
    assert tasks.digest(lambda y: [v for v in y]) == tasks.digest(lambda y: [v for v in y])  # nested code, no address


def test_a_call_inside_jit_or_an_unusable_directory_runs_alone(launch, monkeypatch, tmp_path):
    def inside_jit(rank):
        jax.jit(lambda x: x + tasks.meet(lambda: "x"))(1.0)  # False: a traced call is never shared
        return tasks._state["alone"], tasks._state["call"]
    assert launch(inside_jit) == [(False, 0)] * 2
    (tmp_path / "file").write_text("")
    monkeypatch.setenv("ESSOS_TASK_DIR", str(tmp_path / "file"))  # a file, not a directory
    with pytest.warns(UserWarning, match="cannot exchange files"):
        assert launch(lambda rank: tasks.meet(lambda: "x") if rank == 0 else None)[0] is False


def test_tasks_that_agree_split_and_gather_in_rank_order(launch):
    def call(rank):
        split = tasks.meet(lambda: "same")
        mine = {"x": np.arange(3) + 3 * rank, "ok": np.array([True, False, True])}
        return split, tasks.gather(mine, 5)
    for split, gathered in launch(call):
        assert split
        np.testing.assert_array_equal(gathered["x"], np.arange(5))
        assert gathered["ok"].shape == (5,)


def test_files_a_crashed_run_left_do_not_reach_the_results(launch, tmp_path):
    def call(rank):
        if rank == 0:  # what a crashed launch with the same key left: another call's verdict and slice
            os.makedirs(tasks._folder(), exist_ok=True)
            tasks._put(os.path.join(tasks._folder(), "0.old.decision"), b"split")
            tasks._put(os.path.join(tasks._folder(), "0.old.1.npz"), b"garbage")
        assert tasks.meet(lambda: "new")
        return tasks.gather({"x": np.arange(2) + 2 * rank}, 4)
    for gathered in launch(call):
        np.testing.assert_array_equal(gathered["x"], np.arange(4))


def test_tasks_that_differ_run_alone_from_then_on(launch):
    def call(rank):
        return tasks.meet(lambda: str(rank)), tasks.meet(lambda: "same"), tasks._state["alone"]
    assert launch(call) == [(False, False, True)] * 2


@pytest.mark.filterwarnings("ignore:essos")
def test_a_peer_that_never_comes_or_has_left_ends_the_coordination(launch, monkeypatch, tmp_path):
    monkeypatch.setattr(tasks, "GRACE", 0.2)
    with pytest.warns(UserWarning, match="tracing alone"):  # no heartbeat of task 1: not waited for beyond the grace
        assert launch(lambda rank: tasks.meet(lambda: "x") if rank == 0 else None)[0] is False

    def leaves(rank):
        if rank == 1:
            os.makedirs(tasks._folder(), exist_ok=True)
            tasks._leave(tasks._folder(), 1, 2)
            return None
        return tasks.meet(lambda: "x")
    # rank 1 leaves at once; rank 0 sees its done marker (or decides alone on the timeout) and does not wait for it
    assert launch(leaves)[0] is False


def test_a_peer_that_beats_is_waited_for_until_it_calls_or_differs(launch, monkeypatch):
    def late(rank):  # task 1 runs ESSOS (heartbeat) but reaches the call after 0.5 s: the wait is for it
        if rank == 1:
            tasks.start()
            time.sleep(0.5)
        return tasks.meet(lambda: "same")
    assert launch(late) == [True, True]
    monkeypatch.setattr(tasks, "GRACE", 0.0)

    def differs(rank):  # task 1 calls at once with another call; task 0, still busy, must not wait for its own
        if rank == 0:
            time.sleep(0.3)
        t = time.monotonic()
        return tasks.meet(lambda: str(rank)), time.monotonic() - t
    assert [r[0] for r in launch(differs)] == [False, False]


@pytest.mark.filterwarnings("ignore:essos")
def test_a_peer_that_beats_but_never_calls_is_waited_for_at_most_the_timeout(launch, monkeypatch):
    monkeypatch.setenv("ESSOS_TASK_TIMEOUT", "0.3")

    def call(rank):
        if rank == 1:
            tasks.start()
            return None
        return tasks.meet(lambda: "x")
    assert launch(call)[0] is False


@pytest.mark.filterwarnings("ignore:essos")
@pytest.mark.parametrize("killed", [False, True])
def test_gather_gives_up_when_a_peer_leaves_or_dies_without_its_slice(launch, monkeypatch, killed):
    monkeypatch.setattr(tasks, "BEAT", 0.02)
    beat = tasks._beat
    monkeypatch.setattr(tasks, "_beat", lambda folder, me: beat(folder, me) if me == 0 else None)  # task 1 stops beating

    def call(rank):
        assert tasks.meet(lambda: "same")
        if rank == 1:
            if not killed:  # a clean exit before sending; a killed task just goes silent
                tasks._leave(tasks._folder(), 1, 2)
            return None
        return tasks.gather({"x": np.arange(2)}, 4)
    assert launch(call)[0] is None


def test_the_first_task_removes_the_exchange_directory_once_all_have_left(launch, tmp_path):
    def call(rank):
        assert tasks.meet(lambda: "same")
        tasks.gather({"x": np.arange(2)}, 4)
        tasks._leave(tasks._folder(), rank, 2)
    launch(call)
    assert not any(tmp_path.iterdir())


def test_tracing_splits_the_particles_between_tasks_and_matches_one_task(launch):
    curve = jnp.zeros((1, 3, 3)).at[0, 0, 2].set(0.5).at[0, 1, 1].set(0.5)
    field = BiotSavart(Coils(Curves(curve, n_segments=16, stellsym=False), jnp.array([1e6])))
    start = jnp.stack([jnp.linspace(-0.2, 0.2, 5), jnp.zeros(5), jnp.linspace(-0.2, 0.2, 5)], 1)  # not a multiple of 2

    def trace(**kwargs):
        return Tracing(field=field, model="FieldLine", initial_conditions=start, maxtime=1e-2, timestep=1e-3,
                       times_to_trace=4, progress=False, devices=jax.devices()[:1], **kwargs).trajectories
    both = launch(lambda rank: np.asarray(trace()))
    assert tasks.rank() == 0  # layout is patched only inside the fixture's threads
    np.testing.assert_array_equal(both[0], both[1])
    single = np.asarray(trace())
    assert both[0].shape == single.shape
    np.testing.assert_allclose(both[0], single, rtol=1e-12, atol=1e-14)


def test_unbound_tasks_take_blocks_of_cores_that_keep_hyperthread_siblings_together(monkeypatch):
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    assert tasks._sibling(10**6) == 10**6  # no such cpu: itself
    cpus = set(range(8))
    monkeypatch.setattr(tasks.os, "sched_getaffinity", lambda _: set(cpus), raising=False)
    monkeypatch.setattr(tasks.os, "sched_setaffinity", lambda _, new: cpus.clear() or cpus.update(new), raising=False)
    monkeypatch.setattr(tasks, "_sibling", lambda c: c % 4)  # cpu c and c + 4 share a core
    monkeypatch.setenv("SLURM_CPUS_ON_NODE", "8")
    tasks.share_node(1, 4)
    assert cpus == {1, 5}
    tasks.share_node(0, 2)  # already bound: fewer cores than the allocation
    assert cpus == {1, 5}
    cpus.update(range(8))
    tasks.share_node(0, 16)  # more tasks than cores: an empty block leaves the task as it is
    assert cpus == set(range(8))


def test_a_task_bound_to_one_core_is_warned(monkeypatch):
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setattr(tasks.os, "sched_getaffinity", lambda _: {3}, raising=False)
    monkeypatch.setattr(tasks.os, "sched_setaffinity", lambda *_: None, raising=False)
    monkeypatch.setattr(tasks.os, "cpu_count", lambda: 64)
    with pytest.warns(UserWarning, match="--bind-to none"):
        tasks.share_node(0, 4)


@pytest.mark.parametrize("gpus, local, size, expected", [("0,1,2,3", 1, 4, ("1", None)), ("0,1,2,3", 1, 2, ("2,3", None)),
                                                         ("0,1,2,3", 5, 8, ("1", "false")), ("2", 3, 4, ("2", "false"))])
def test_tasks_that_see_all_gpus_of_a_node_take_their_own(monkeypatch, gpus, local, size, expected):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", gpus)
    monkeypatch.delenv("XLA_PYTHON_CLIENT_PREALLOCATE", raising=False)
    monkeypatch.delenv("JAX_PLATFORMS", raising=False)
    monkeypatch.delattr(tasks.os, "sched_setaffinity", raising=False)  # leave the cores of the test process alone
    tasks.share_node(local, size)
    assert (os.environ["CUDA_VISIBLE_DEVICES"], os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE")) == expected


@pytest.mark.filterwarnings("ignore:essos")
def test_start_is_once_and_a_failed_heartbeat_file_runs_alone(launch, monkeypatch):
    def call(rank):
        tasks.start()
        t0 = tasks._state["t0"]
        tasks.start()
        assert tasks._state["t0"] == t0
        return t0 is not None
    assert launch(call) == [True, True]
    monkeypatch.setattr(tasks, "_put", lambda *a: (_ for _ in ()).throw(OSError("full")))  # the directory exists
    with pytest.warns(UserWarning, match="cannot exchange files"):
        assert launch(lambda rank: tasks.meet(lambda: "x") if rank == 0 else None)[0] is False


def test_a_peer_with_another_call_ends_the_wait_before_the_last_peer_arrives(monkeypatch, tmp_path):
    monkeypatch.setattr(tasks, "layout", lambda environ=None: (0, 3, 0, 3, "k3"))
    monkeypatch.setattr(tasks.atexit, "register", lambda *a: None)
    monkeypatch.setattr(tasks, "_state", {"call": 0, "alone": False, "tag": None, "t0": None})
    monkeypatch.setenv("ESSOS_TASK_DIR", str(tmp_path))
    os.makedirs(tasks._folder())
    tasks._put(os.path.join(tasks._folder(), "0.1.hello"), b"other")  # task 2 has not come
    assert tasks.meet(lambda: "mine") is False
    tasks._put(os.path.join(tasks._folder(), "done.0"))  # stop the heartbeat thread
