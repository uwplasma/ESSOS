"""Tasks of one launch, in one process: each thread plays a task (its own layout and call counter)."""
import threading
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
    def __init__(self):
        self.state = {"call": 0, "alone": False}
        self.me = None

    def __getitem__(self, key):
        return self.state[key]

    def __setitem__(self, key, value):
        self.state[key] = value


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
    assert tasks.layout({k: v for k, v in mpirun.items() if k != "PMIX_NAMESPACE"}) == (0, 1, 0, 1, None)  # unnamed  # mpirun inside an allocation sets both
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


def test_tasks_that_differ_run_alone_from_then_on(launch):
    def call(rank):
        return tasks.meet(lambda: str(rank)), tasks.meet(lambda: "same"), tasks._state["alone"]
    assert launch(call) == [(False, False, True)] * 2


@pytest.mark.filterwarnings("ignore:essos")
def test_a_peer_that_never_comes_or_has_left_ends_the_coordination(launch, monkeypatch, tmp_path):
    monkeypatch.setenv("ESSOS_TASK_TIMEOUT", "0.2")
    with pytest.warns(UserWarning, match="tracing alone"):
        assert launch(lambda rank: tasks.meet(lambda: "x") if rank == 0 else None)[0] is False

    def leaves(rank):
        if rank == 1:
            tasks._leave(tasks._folder(), 1, 2)
            return None
        return tasks.meet(lambda: "x")
    # rank 1 leaves at once; rank 0 sees its done marker (or decides alone on the timeout) and does not wait for it
    assert launch(leaves)[0] is False


def test_gather_gives_up_when_a_peer_leaves_without_its_slice(launch):
    def call(rank):
        if rank == 1:
            assert tasks.meet(lambda: "same")
            tasks._leave(tasks._folder(), 1, 2)  # exits before sending
            return None
        assert tasks.meet(lambda: "same")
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
    assert tasks._sibling(10**6) == 10**6  # no such cpu: itself
    cpus = set(range(8))
    monkeypatch.setattr(tasks.os, "sched_getaffinity", lambda _: set(cpus), raising=False)
    monkeypatch.setattr(tasks.os, "sched_setaffinity", lambda _, new: cpus.clear() or cpus.update(new), raising=False)
    monkeypatch.setattr(tasks, "_sibling", lambda c: c % 4)  # cpu c and c + 4 share a core
    monkeypatch.setenv("SLURM_CPUS_ON_NODE", "8")
    tasks.share_cores(1, 4)
    assert cpus == {1, 5}
    tasks.share_cores(0, 2)  # already bound: fewer cores than the allocation
    assert cpus == {1, 5}
    cpus.update(range(8))
    tasks.share_cores(0, 16)  # more tasks than cores: an empty block leaves the task as it is
    assert cpus == set(range(8))
