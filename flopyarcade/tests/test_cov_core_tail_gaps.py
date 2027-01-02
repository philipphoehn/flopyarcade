"""T10 - core long-tail coverage gaps.

Covers previously-untested paths in three pure modules:

    flopyarcade/multi_particle.py       36 statements
    flopyarcade/mlflow_integration.py   36 statements
    flopyarcade/video_export.py         22 statements

Design rules carried over from the approved coverage roadmap (task T10):

* Test-only change.  No production code is touched.
* No golden-value asset is read, written, regenerated or depended upon.
* Assertions are derived from each function's documented contract
  (validation rules, invariants, documented return shapes) - never from a
  recorded snapshot of whatever the code currently returns.
* Deterministic and isolated: no network, no subprocess, no writes outside
  ``tmp_path``, no real solver, no real animation encoding.
"""

from __future__ import annotations

import sys
import types

import pytest

from flopyarcade.mlflow_integration import (
    MetricRecorder,
    MLflowLogger,
    TrackingConfig,
    compare_runs,
    format_run_report,
)
from flopyarcade.multi_particle import (
    MultiParticleController,
    compute_reward,
    make_envtype,
    parse_envtype,
    spawn_particles,
)
from flopyarcade.video_export import (
    VideoConfig,
    VideoExporter,
    validate_export,
)


# ---------------------------------------------------------------------------
# multi_particle - envtype helpers and reward contract
# ---------------------------------------------------------------------------


class TestMultiParticleHelpers:
    def test_make_envtype_rejects_non_positive_particle_count(self):
        with pytest.raises(ValueError, match='n_particles must be >= 1'):
            make_envtype('1s-d', 0)

    def test_make_envtype_rejects_invalid_base(self):
        with pytest.raises(ValueError, match='not a valid single-particle envtype'):
            make_envtype('not-an-envtype', 2)

    def test_make_envtype_single_particle_returns_base_unchanged(self):
        assert make_envtype('2s-c', 1) == '2s-c'

    def test_make_envtype_appends_particle_suffix(self):
        assert make_envtype('3r-d', 10) == '3r-d-10p'

    def test_make_envtype_roundtrips_through_parse(self):
        for base in ('1s-d', '2s-c', '6r-c'):
            for n in (1, 4, 12):
                assert parse_envtype(make_envtype(base, n)) == (base, n)

    def test_parse_envtype_rejects_unrecognised(self):
        with pytest.raises(ValueError, match='Unrecognised envtype'):
            parse_envtype('???')

    def test_spawn_rejects_non_positive_count(self):
        with pytest.raises(ValueError, match='n must be >= 1'):
            spawn_particles(0, 100.0, 100.0, 1.0, 0.0)

    def test_spawn_rejects_domain_smaller_than_buffer(self):
        with pytest.raises(ValueError, match=r'must exceed 2\*buffer_y'):
            spawn_particles(1, 100.0, 10.0, 1.0, 0.0, buffer_y=20.0)

    def test_spawn_positions_respect_documented_geometry(self):
        positions = spawn_particles(5, 100.0, 200.0, 2.0, 7.5, buffer_y=20.0, seed=0)
        assert len(positions) == 5
        x_expected = 100.0 - 1.1 * 2.0
        for x, y, z in positions:
            assert x == pytest.approx(x_expected)
            assert 20.0 <= y <= 180.0
            assert z == pytest.approx(7.5)

    def test_spawn_is_reproducible_for_same_seed(self):
        a = spawn_particles(3, 100.0, 200.0, 1.0, 0.0, seed=42)
        b = spawn_particles(3, 100.0, 200.0, 1.0, 0.0, seed=42)
        assert a == b

    def test_compute_reward_matches_documented_formula(self):
        # documented: (captured / total) * base_reward - step_penalty
        assert compute_reward(3, 4, base_reward=2.0, step_penalty=0.25) == pytest.approx(1.25)

    def test_compute_reward_validates_total(self):
        with pytest.raises(ValueError, match='total must be >= 1'):
            compute_reward(0, 0)

    def test_compute_reward_validates_negative_captured(self):
        with pytest.raises(ValueError, match='captured must be >= 0'):
            compute_reward(-1, 3)

    def test_compute_reward_rejects_captured_above_total(self):
        with pytest.raises(ValueError, match='cannot exceed total'):
            compute_reward(4, 3)


# ---------------------------------------------------------------------------
# multi_particle - controller state machine
# ---------------------------------------------------------------------------


class TestMultiParticleController:
    def test_rejects_non_positive_particle_count(self):
        with pytest.raises(ValueError, match='n_particles must be >= 1'):
            MultiParticleController(n_particles=0)

    def test_set_positions_rejects_length_mismatch(self):
        ctrl = MultiParticleController(n_particles=2)
        with pytest.raises(ValueError, match='Expected 2 positions'):
            ctrl.set_positions([[0.0, 0.0, 0.0]])

    def test_set_positions_stores_tuples(self):
        ctrl = MultiParticleController(n_particles=2)
        ctrl.set_positions([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        assert ctrl.particles[0].position == (1.0, 2.0, 3.0)
        assert ctrl.particles[1].position == (4.0, 5.0, 6.0)

    def test_update_position_rejects_out_of_range(self):
        ctrl = MultiParticleController(n_particles=2)
        with pytest.raises(IndexError, match='out of range'):
            ctrl.update_position(2, [1.0, 1.0, 1.0])
        with pytest.raises(IndexError, match='out of range'):
            ctrl.update_position(-1, [1.0, 1.0, 1.0])

    def test_update_position_stores_tuple(self):
        ctrl = MultiParticleController(n_particles=1)
        ctrl.update_position(0, [1.5, 2.5, 3.5])
        assert ctrl.particles[0].position == (1.5, 2.5, 3.5)

    def test_mark_captured_rejects_out_of_range(self):
        ctrl = MultiParticleController(n_particles=1)
        with pytest.raises(IndexError, match='out of range'):
            ctrl.mark_captured([1])

    def test_mark_done_flags_done_without_capturing(self):
        ctrl = MultiParticleController(n_particles=3)
        ctrl.mark_done([0, 2])
        assert ctrl.particles[0].done is True
        assert ctrl.particles[0].captured is False
        assert ctrl.particles[1].done is False
        assert ctrl.active_count == 1

    def test_mark_done_rejects_out_of_range(self):
        ctrl = MultiParticleController(n_particles=2)
        with pytest.raises(IndexError, match='out of range'):
            ctrl.mark_done([2])

    def test_advance_step_counts_only_active_particles(self):
        ctrl = MultiParticleController(n_particles=3)
        ctrl.mark_done([1])
        ctrl.advance_step()
        assert ctrl.current_step == 1
        assert ctrl.particles[0].steps == 1
        assert ctrl.particles[1].steps == 0
        assert ctrl.particles[2].steps == 1

    def test_get_reward_applies_step_penalty(self):
        ctrl = MultiParticleController(n_particles=4, base_reward=2.0, step_penalty=0.5)
        ctrl.mark_captured([0, 1])
        ctrl.advance_step()
        # independent reference: (2/4) * 2.0 - 0.5 * 1 step
        assert ctrl.get_reward() == pytest.approx(0.5)

    def test_episode_done_by_max_steps(self):
        ctrl = MultiParticleController(n_particles=2, max_steps=1)
        assert ctrl.episode_done is False
        ctrl.advance_step()
        assert ctrl.episode_done is True

    def test_episode_done_when_all_particles_done(self):
        ctrl = MultiParticleController(n_particles=2)
        ctrl.mark_done([0, 1])
        assert ctrl.episode_done is True

    def test_reset_clears_state_and_keeps_positions(self):
        ctrl = MultiParticleController(n_particles=2)
        ctrl.set_positions([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
        ctrl.mark_captured([0])
        ctrl.mark_done([1])
        ctrl.advance_step()
        ctrl.reset()
        assert ctrl.current_step == 0
        assert ctrl.captured_count == 0
        assert ctrl.active_count == 2
        assert all(
            p.captured is False and p.done is False and p.steps == 0
            for p in ctrl.particles
        )

    def test_reset_with_positions_replaces_them(self):
        ctrl = MultiParticleController(n_particles=2)
        ctrl.reset([[5.0, 6.0, 7.0], [8.0, 9.0, 10.0]])
        assert ctrl.particles[1].position == (8.0, 9.0, 10.0)

    def test_reset_with_positions_validates_length(self):
        ctrl = MultiParticleController(n_particles=2)
        with pytest.raises(ValueError, match='Expected 2 positions'):
            ctrl.reset([[0.0, 0.0, 0.0]])

    def test_to_dict_reports_state(self):
        ctrl = MultiParticleController(n_particles=2, base_reward=1.0)
        ctrl.mark_captured([0])
        data = ctrl.to_dict()
        assert data['n_particles'] == 2
        assert data['current_step'] == 0
        assert data['captured_count'] == 1
        assert data['active_count'] == 1
        assert data['episode_done'] is False
        assert data['reward'] == pytest.approx(0.5)
        assert len(data['particles']) == 2
        assert data['particles'][0]['captured'] is True
        assert data['particles'][1]['captured'] is False

    def test_repr_mentions_configuration_and_counts(self):
        ctrl = MultiParticleController(n_particles=3)
        text = repr(ctrl)
        assert 'MultiParticleController' in text
        assert 'n=3' in text
        assert 'captured=0' in text


# ---------------------------------------------------------------------------
# mlflow_integration - fake mlflow module (mlflow is not a hard dependency)
# ---------------------------------------------------------------------------


def _fake_mlflow(monkeypatch, *, run_id='mlflow-run-42', raise_on=None):
    """Install a recording fake ``mlflow`` module and return its call log."""
    calls = {
        'experiments': [],
        'started': [],
        'params': [],
        'metrics': [],
        'artifacts': [],
        'tags': [],
        'ended': [],
    }

    class _Info:
        def __init__(self, rid):
            self.run_id = rid

    class _Run:
        def __init__(self, rid):
            self.info = _Info(rid)

    def _boom(name):
        if raise_on == name:
            raise RuntimeError('fake mlflow failure: %s' % name)

    mod = types.ModuleType('mlflow')

    def set_experiment(name):
        _boom('set_experiment')
        calls['experiments'].append(name)

    def start_run(run_name=None):
        _boom('start_run')
        calls['started'].append(run_name)
        return _Run(run_id)

    def active_run():
        return _Run(run_id)

    def log_param(key, value):
        _boom('log_param')
        calls['params'].append((key, value))

    def log_metric(key, value, step):
        _boom('log_metric')
        calls['metrics'].append((key, value, step))

    def log_artifact(path):
        calls['artifacts'].append(path)

    def set_tag(key, value):
        calls['tags'].append((key, value))

    def end_run(status=None):
        _boom('end_run')
        calls['ended'].append(status)

    mod.set_experiment = set_experiment
    mod.start_run = start_run
    mod.active_run = active_run
    mod.log_param = log_param
    mod.log_metric = log_metric
    mod.log_artifact = log_artifact
    mod.set_tag = set_tag
    mod.end_run = end_run
    monkeypatch.setitem(sys.modules, 'mlflow', mod)
    return calls


def _recorder(**cfg):
    return MetricRecorder(TrackingConfig(**cfg))


class TestMLflowLoggerWithMlflowAvailable:
    def test_start_run_adopts_mlflow_run_id(self, monkeypatch):
        calls = _fake_mlflow(monkeypatch, run_id='mlflow-run-42')
        logger = MLflowLogger(_recorder(run_name='my-run'))
        run_id = logger.start_run()
        assert run_id == 'mlflow-run-42'
        assert calls['experiments'] == ['flopyarcade']
        assert calls['started'] == ['my-run']
        assert logger.summary()['status'] == 'RUNNING'

    def test_start_run_falls_back_to_generated_run_name(self, monkeypatch):
        calls = _fake_mlflow(monkeypatch, run_id='r1')
        logger = MLflowLogger(_recorder())  # run_name defaults to ''
        run_id = logger.start_run()
        assert len(calls['started']) == 1
        assert isinstance(calls['started'][0], str) and calls['started'][0]
        assert run_id == 'r1'

    def test_start_run_swallows_mlflow_configuration_failure(self, monkeypatch):
        calls = _fake_mlflow(monkeypatch, raise_on='set_experiment')
        logger = MLflowLogger(_recorder())
        run_id = logger.start_run()
        # documented fallback: a locally generated id is still returned
        assert isinstance(run_id, str) and len(run_id) == 36
        # and no mlflow interaction happened afterwards (flush is a no-op)
        logger.flush()
        assert calls['params'] == []
        assert calls['metrics'] == []

    def test_start_run_swallows_param_logging_failure(self, monkeypatch):
        _fake_mlflow(monkeypatch, run_id='r1', raise_on='log_param')
        rec = _recorder()
        rec.log_param('lr', 0.1)
        logger = MLflowLogger(rec)
        run_id = logger.start_run()  # must not raise
        assert run_id == 'r1'

    def test_flush_logs_params_metrics_artifacts_and_tags(self, monkeypatch):
        calls = _fake_mlflow(monkeypatch, run_id='r1')
        rec = _recorder()
        logger = MLflowLogger(rec)
        logger.start_run()
        rec.log_param('lr', 0.1)
        rec.log_metric(0, 'reward', 1.5)
        rec.log_metric(1, 'reward', 2.5)
        rec.log_artifact('/tmp/a.txt')
        rec.set_tag('split', 'train')
        calls['params'].clear()
        logger.flush()
        assert calls['params'] == [('lr', 0.1)]
        assert calls['metrics'] == [('reward', 1.5, 0), ('reward', 2.5, 1)]
        assert calls['artifacts'] == ['/tmp/a.txt']
        assert calls['tags'] == [('split', 'train')]

    def test_flush_swallows_mlflow_errors(self, monkeypatch):
        _fake_mlflow(monkeypatch, run_id='r1')
        rec = _recorder()
        logger = MLflowLogger(rec)
        logger.start_run()
        rec.log_metric(0, 'reward', 1.0)
        monkeypatch.setitem(
            sys.modules, 'mlflow', types.SimpleNamespace(log_metric=lambda *a, **k: (_ for _ in ()).throw(RuntimeError('x')))
        )
        logger.flush()  # documented: silent fallback, never raises

    def test_end_run_ends_mlflow_run_with_status(self, monkeypatch):
        calls = _fake_mlflow(monkeypatch, run_id='r1')
        logger = MLflowLogger(_recorder())
        logger.start_run()
        logger.end_run('FAILED')
        assert calls['ended'] == ['FAILED']
        assert logger.summary()['status'] == 'FAILED'

    def test_end_run_swallows_mlflow_failure(self, monkeypatch):
        _fake_mlflow(monkeypatch, run_id='r1', raise_on='end_run')
        logger = MLflowLogger(_recorder())
        logger.start_run()
        logger.end_run('FINISHED')  # must not raise
        assert logger.summary()['status'] == 'FINISHED'

    def test_safe_log_param_is_noop_without_active_run(self, monkeypatch):
        _fake_mlflow(monkeypatch, run_id='unused')
        logger = MLflowLogger(_recorder())
        logger._safe_log_param('lr', 0.1)  # no run started -> no-op, no raise


class TestMLflowFallbackWithoutMlflow:
    def test_start_run_generates_local_uuid_when_mlflow_missing(self, monkeypatch):
        monkeypatch.setitem(sys.modules, 'mlflow', None)
        rec = _recorder()
        logger = MLflowLogger(rec)
        run_id = logger.start_run()
        assert len(run_id) == 36
        assert logger.summary()['status'] == 'RUNNING'
        # documented JSON fallback still works

    def test_flush_and_end_run_are_safe_without_mlflow(self, monkeypatch):
        monkeypatch.setitem(sys.modules, 'mlflow', None)
        rec = _recorder()
        rec.log_param('a', 1)
        rec.log_metric(0, 'm', 1.0)
        logger = MLflowLogger(rec)
        logger.start_run()
        logger.flush()
        logger.end_run()
        assert logger.summary()['n_params'] == 1


class TestCompareRunsWinner:
    def test_winner_is_a_when_only_a_reports_reward(self):
        a = {'params': {}, 'metrics': {'reward': [(0, 3.0)]}}
        b = {'params': {}, 'metrics': {'loss': [(0, 0.1)]}}
        result = compare_runs(a, b)
        assert result['winner'] == 'a'

    def test_winner_is_b_when_only_b_reports_reward(self):
        a = {'params': {}, 'metrics': {'loss': [(0, 0.5)]}}
        b = {'params': {}, 'metrics': {'reward': [(0, 1.0)]}}
        result = compare_runs(a, b)
        assert result['winner'] == 'b'

    def test_winner_is_none_without_any_reward(self):
        result = compare_runs({'params': {}, 'metrics': {}}, {'params': {}, 'metrics': {}})
        assert result['winner'] is None

    def test_param_diffs_report_both_values(self):
        result = compare_runs(
            {'params': {'lr': 0.1}, 'metrics': {}},
            {'params': {'lr': 0.2}, 'metrics': {}},
        )
        assert result['param_diffs'] == {'lr': {'a': 0.1, 'b': 0.2}}


def test_format_run_report_marks_every_empty_section():
    report = format_run_report(_recorder())
    assert report.count('(none)') == 4
    assert 'Params (0):' in report
    assert 'Metrics (0 keys, 0 points):' in report
    assert 'Artifacts (0):' in report
    assert 'Tags (0):' in report
    assert report.startswith('=== FloPyArcade Run Report ===')
    assert report.rstrip().endswith('=== End of Report ===')


# ---------------------------------------------------------------------------
# video_export - render path without a real encoder
# ---------------------------------------------------------------------------


def _patch_animation(monkeypatch):
    """Replace FuncAnimation so the update closure runs deterministically."""
    import matplotlib.animation as mla

    created = {}

    class FakeFuncAnimation:
        def __init__(self, fig, func, frames=None, interval=None, blit=False):
            created['func'] = func
            created['frames'] = list(frames or [])
            created['interval'] = interval
            created['saves'] = []
            for i in created['frames']:
                func(i)

        def save(self, path, writer=None, dpi=None):
            created['saves'].append({'path': path, 'writer': writer, 'dpi': dpi})

    monkeypatch.setattr(mla, 'FuncAnimation', FakeFuncAnimation)
    return created


def _patch_writers(monkeypatch):
    """Stub both writers so the test never depends on ffmpeg being present."""
    import matplotlib.animation as mla

    chosen = {}

    class PillowStub:
        kind = 'pillow'

        def __init__(self, *a, **k):
            chosen['writer'] = 'pillow'
            chosen['kwargs'] = k

    class FfmpegStub:
        kind = 'ffmpeg'

        def __init__(self, *a, **k):
            chosen['writer'] = 'ffmpeg'
            chosen['kwargs'] = k

    monkeypatch.setattr(mla, 'PillowWriter', PillowStub)
    monkeypatch.setattr(mla, 'FFMpegWriter', FfmpegStub)
    return chosen


def _head_grid(n=5):
    return [[float(i * n + j) for j in range(n)] for i in range(n)]


def test_total_duration_is_zero_when_fps_is_not_positive():
    exp = VideoExporter(VideoConfig(fps=0))
    exp.add_frame(t=0)
    assert exp.total_duration() == 0.0


def test_total_duration_matches_frames_over_fps():
    exp = VideoExporter(VideoConfig(fps=10))
    for i in range(5):
        exp.add_frame(t=i)
    assert exp.total_duration() == pytest.approx(0.5)


def test_render_matplotlib_requires_at_least_one_frame(tmp_path):
    exp = VideoExporter()
    with pytest.raises(ValueError, match='No frames to render'):
        exp.render_matplotlib(str(tmp_path / 'x.gif'))


def test_render_matplotlib_handles_empty_particles_and_unit_limits(tmp_path, monkeypatch):
    """Empty coordinates exercise the dummy-scatter, unit-limit and empty-trail branches.

    Deliberately does NOT pass a head grid: ``video_export.py:193`` calls
    ``ax.contourf(..., zdir="z", zoffset=0)`` and matplotlib 3.11 removed the
    ``zoffset`` keyword, so that branch cannot be executed here without a
    production change. Recorded as residual instead of stubbed around.
    """
    created = _patch_animation(monkeypatch)
    chosen = _patch_writers(monkeypatch)

    exp = VideoExporter(VideoConfig(fps=10, resolution=(200, 150), title='T'))
    # 2 columns -> not usable 3D coordinates -> x/y/z stay empty
    exp.add_frame(t=0, particle_positions=[[1.0, 2.0]])
    exp.add_frame(t=1)

    out = exp.render_matplotlib(str(tmp_path / 'anim.gif'))

    assert out == str(tmp_path / 'anim.gif')
    assert created['frames'] == [0, 1]
    assert chosen['writer'] == 'pillow'
    assert created['saves'][0]['writer'] is not None


def test_render_matplotlib_uses_ffmpeg_writer_for_mp4(tmp_path, monkeypatch):
    created = _patch_animation(monkeypatch)
    chosen = _patch_writers(monkeypatch)

    exp = VideoExporter(VideoConfig(fps=10, resolution=(200, 150)))
    exp.add_frame(t=0, particle_positions=[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    exp.add_frame(t=1, particle_positions=[[2.0, 3.0, 4.0]])

    out = exp.render_matplotlib(str(tmp_path / 'anim.mp4'))

    assert out == str(tmp_path / 'anim.mp4')
    assert chosen['writer'] == 'ffmpeg'
    assert chosen['kwargs']['fps'] == 10
    assert created['frames'] == [0, 1]


def test_render_matplotlib_appends_mp4_extension_when_missing(tmp_path, monkeypatch):
    _patch_animation(monkeypatch)
    chosen = _patch_writers(monkeypatch)

    exp = VideoExporter(VideoConfig(fps=10, resolution=(200, 150)))
    exp.add_frame(t=0, particle_positions=[[0.0, 0.0, 0.0]])

    out = exp.render_matplotlib(str(tmp_path / 'noext'))

    assert out == str(tmp_path / 'noext.mp4')
    assert chosen['writer'] == 'ffmpeg'


def test_render_matplotlib_falls_back_to_gif_when_ffmpeg_unavailable(
    tmp_path, monkeypatch
):
    import matplotlib.animation as mla

    created = _patch_animation(monkeypatch)
    chosen = _patch_writers(monkeypatch)

    def broken_ffmpeg(*a, **k):
        raise OSError('ffmpeg not installed')

    monkeypatch.setattr(mla, 'FFMpegWriter', broken_ffmpeg)

    exp = VideoExporter(VideoConfig(fps=10, resolution=(200, 150)))
    exp.add_frame(t=0, particle_positions=[[1.0, 1.0, 1.0]])

    out = exp.render_matplotlib(str(tmp_path / 'anim.mp4'))

    assert out == str(tmp_path / 'anim.gif')
    assert chosen['writer'] == 'pillow'


def test_validate_export_reports_empty_file(tmp_path):
    path = tmp_path / 'empty.mp4'
    path.write_bytes(b'')
    result = validate_export(str(path))
    assert result['valid'] is False
    assert result['size_bytes'] == 0
    assert result['extension'] == '.mp4'
    assert 'empty' in result['error'].lower()


def test_validate_export_accepts_non_empty_supported_file(tmp_path):
    path = tmp_path / 'good.mp4'
    path.write_bytes(b'\x00' * 16)
    result = validate_export(str(path))
    assert result['valid'] is True
    assert result['size_bytes'] == 16
    assert result['error'] is None
