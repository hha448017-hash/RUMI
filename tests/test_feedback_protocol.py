import pytest
from types import SimpleNamespace
from rumi.utility import IndependentUtility, RumiUtility
from scripts.run_rumi_cpu_gate import _apply_due
from scripts.run_longmemeval import _apply_due_feedback


@pytest.mark.parametrize('cls', [IndependentUtility, RumiUtility])
@pytest.mark.parametrize('delay', [0, 3])
def test_cpu_weighted_queue_matches_gpu_queue(cls, delay):
    groups = {'a': 'g', 'b': 'g'}
    cpu, gpu = cls(groups), cls(groups)
    weights = {'a': .2, 'b': .8}
    event = {'due': delay, 'selected': ['a', 'b'], 'weights': weights,
             'observed': 1, 'effective_mass': 1.5}
    gpu_event = {'due_step': delay, 'selected_ids': ['a', 'b'],
                 'credit_weights': weights, 'observed_feedback': 1,
                 'effective_mass': 1.5}
    method = SimpleNamespace(utility=gpu, pending_feedback=[gpu_event])
    pending = [event]
    for step in range(delay+1):
        pending, applied = _apply_due(pending, cpu, step, True)
        assert applied == _apply_due_feedback(method, step)
        assert applied == int(step == delay)
        for key in groups:
            assert cpu.counts[key] == pytest.approx(gpu.counts[key])
    assert not pending and not method.pending_feedback
    assert sum(v[1] for v in cpu.counts.values()) == pytest.approx(1.5)
