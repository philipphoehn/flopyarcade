#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""T9 (part 1/2) -- coverage gaps in ``arcade.py``, ``play.py`` and ``play_split.py``.

Roadmap task **T9** of the coverage audit (section 4).

Design rules honoured here:

* **Test-only.** No production module is modified.
* **Golden-safe.** Nothing reads or writes ``golden_outputs.json``, a snapshot
  fixture, or ``flopyarcade/surrogates/data/``. No MODFLOW/MODPATH solver runs.
* **Independent references.** Assertions re-derive the documented contract of
  each unit (precedence order, key maps, reward accumulation, teardown rules),
  never a snapshot of whatever the code returns today.
* **Deterministic and headless.** No window, no network, writes only to
  ``tmp_path``.
"""

import argparse
import time

import pytest

from flopyarcade.arcade import FloPyArcade
from flopyarcade.play import has_arguments, str_to_bool
from flopyarcade.play_split import (
    LEFT_KEYS,
    P2_MODE_LABELS,
    RIGHT_KEYS,
    SplitScreenGame,
)


# --------------------------------------------------------------------------------------
# fakes
# --------------------------------------------------------------------------------------


class RecordingAgent:
    """Stands in for ``FloPyAgent``; records every ``getAction`` call."""

    def __init__(self):
        self.calls = []

    def getAction(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return args[0]


class FakeActionEnv:
    """Environment stub with the attribute surface ``FloPyArcade`` relies on.

    Attribute values are distinctive sentinels so a test can prove the game read
    from *this* env rather than from a default.
    """

    ENVTYPE = '1s-d'
    actionType = 'discrete'
    actionSpace = ['up', 'down', 'left', 'right', 'keep']
    actionSpaceSize = 5
    observationsVectorNormalized = [0.11, 0.22]
    stressesVectorNormalized = [0.33]
    heads = 'HEADS_SENTINEL'
    wellCoords = 'WELL_SENTINEL'
    trajectories = 'TRAJECTORIES_SENTINEL'
    success = True

    def __init__(self, steps_before_done=3, step_reward=1.5):
        self.done = False
        self.steps_taken = 0
        self.teardown_called = False
        self._steps_before_done = steps_before_done
        self._step_reward = step_reward

    def step(self, action=None, **kwargs):
        self.steps_taken += 1
        done = self.steps_taken >= self._steps_before_done
        if done:
            self.done = True
        return [0.11, 0.22], self._step_reward, done, None, {}

    def teardown(self):
        self.teardown_called = True


def make_bare_arcade(**overrides):
    """A ``FloPyArcade`` configured directly, bypassing the real environment."""
    game = FloPyArcade.__new__(FloPyArcade)
    defaults = dict(
        actions=None,
        timeSteps=0,
        done=False,
        success=False,
        rewardTotal=0.0,
        observations=None,
        actionSpace=None,
        MANUALCONTROL=False,
        MODELNAMELOAD=None,
        agent=None,
        agentObj=RecordingAgent(),
        env=FakeActionEnv(),
        keepTimeSeries=False,
        NAGENTSTEPS=3,
        SURROGATESIMULATOR=None,
        BLIT=True,
        SMOOTH_FRAMES=4,
        SMOOTH_SUBDIV=10,
        ACTION_BAR=True,
        MODELNAME='unittest',
        ANIMATIONFOLDER='unittest',
        PATHMF2005=None,
        PATHMP6=None,
        nLay=1,
        nRow=4,
        nCol=4,
        OBSPREP='perceptron',
        RENDER=False,
        SAVEPLOT=False,
    )
    defaults.update(overrides)
    for key, value in defaults.items():
        setattr(game, key, value)
    return game


@pytest.fixture()
def fake_agent(monkeypatch):
    """Replace ``FloPyAgent`` so ``_setup_game`` never builds a real network."""
    created = []

    class FakeFloPyAgent(RecordingAgent):
        def __init__(self, *args, **kwargs):
            RecordingAgent.__init__(self)
            self.args = args
            self.kwargs = kwargs
            created.append(self)

    monkeypatch.setattr('flopyarcade.agent.FloPyAgent', FakeFloPyAgent)
    return created


@pytest.fixture()
def fake_env_classes(monkeypatch):
    """Record which ``FloPyEnv`` flavour ``_setup_env`` selects."""
    created = []

    def make_flavour(tag):
        class FakeEnvClass:
            def __init__(self, *args, **kwargs):
                self.args = args
                self.kwargs = kwargs
                created.append((tag, self))

        FakeEnvClass.__name__ = 'Fake%s' % tag
        return FakeEnvClass

    monkeypatch.setattr('flopyarcade.arcade.FloPyEnv', make_flavour('Env'))
    monkeypatch.setattr('flopyarcade.arcade.FloPyEnvSurrogate',
                        make_flavour('EnvSurrogate'))
    return created


# --------------------------------------------------------------------------------------
# arcade.py -- action selection precedence
# --------------------------------------------------------------------------------------


class TestArcadeGetAction:
    """``FloPyArcade._get_action`` documents a fixed precedence order.

    The contract, read from the source, is: scripted ``actions`` first, then
    manual control, then a model name to load, then an attached agent, and only
    then a random action. These tests pin that order independently of the code's
    current output by asserting on the *first* branch that applies.
    """

    def test_scripted_actions_win_and_index_by_current_step(self):
        game = make_bare_arcade(actions=['up', 'down', 'left', 'right'],
                                timeSteps=2)
        assert game._get_action() == 'left'
        assert game.agentObj.calls == []

    def test_manual_control_passes_the_keyed_action(self):
        game = make_bare_arcade(MANUALCONTROL=True)
        game.env.keyPressed = 'up'
        assert game._get_action() == 'manual'
        args, kwargs = game.agentObj.calls[-1]
        assert args == ('manual', 'up')
        assert kwargs == {'actionType': 'discrete'}

    def test_model_name_load_uses_the_normalized_observation(self):
        game = make_bare_arcade(MODELNAMELOAD='mymodel')
        assert game._get_action() == 'modelNameLoad'
        args, kwargs = game.agentObj.calls[-1]
        assert args == ('modelNameLoad',)
        assert kwargs['modelNameLoad'] == 'mymodel'
        assert kwargs['state'] == [0.11, 0.22]
        assert kwargs['actionType'] == 'discrete'

    def test_attached_agent_is_consulted_with_its_state(self):
        game = make_bare_arcade(agent='agent-object')
        assert game._get_action() == 'model'
        args, kwargs = game.agentObj.calls[-1]
        assert args == ('model',)
        assert kwargs['agent'] == 'agent-object'
        assert kwargs['state'] == [0.11, 0.22]

    def test_fallback_is_a_random_action_without_state(self):
        game = make_bare_arcade()
        assert game._get_action() == 'random'
        args, kwargs = game.agentObj.calls[-1]
        assert args == ('random',)
        assert kwargs == {'actionType': 'discrete'}

    def test_manual_precedes_model_name_load(self):
        game = make_bare_arcade(MANUALCONTROL=True, MODELNAMELOAD='m')
        game.env.keyPressed = 'left'
        assert game._get_action() == 'manual'
        assert game.agentObj.calls[-1][0] == ('manual', 'left')

    def test_model_name_load_precedes_attached_agent(self):
        game = make_bare_arcade(MODELNAMELOAD='m', agent='a')
        assert game._get_action() == 'modelNameLoad'

    def test_attached_agent_precedes_random(self):
        game = make_bare_arcade(agent='a')
        assert game._get_action() == 'model'

    def test_empty_action_list_falls_through(self):
        game = make_bare_arcade(actions=[])
        assert game._get_action() == 'random'


# --------------------------------------------------------------------------------------
# arcade.py -- environment setup
# --------------------------------------------------------------------------------------


class TestArcadeSetupEnv:
    """``FloPyArcade._setup_env`` selects and configures the environment.

    Four mutually exclusive branches exist: a pre-built env is adopted verbatim;
    a *string* surrogate goes through the plain env class with a ``surrogate``
    keyword; any other non-None surrogate object uses the legacy wrapper; and the
    default builds the plain env. The two plain-env branches additionally copy
    the game-level blit/smooth/action-bar flags onto the env, the legacy wrapper
    branch does not.
    """

    def test_prebuilt_environment_is_used_verbatim(self, fake_env_classes):
        game = make_bare_arcade()
        prebuilt = object()
        game._setup_env(prebuilt, '1s-d', 7)
        assert game.env is prebuilt
        assert fake_env_classes == []

    def test_plain_environment_receives_configuration(self, fake_env_classes):
        game = make_bare_arcade()
        game._setup_env(None, '3s-d', 11)
        assert len(fake_env_classes) == 1
        tag, env = fake_env_classes[0]
        assert tag == 'Env'
        assert env.kwargs['ENVTYPE'] == '3s-d'
        assert env.kwargs['_seed'] == 11
        assert env.kwargs['initWithSolution'] is True
        assert env.kwargs['MODELNAME'] == 'unittest'
        assert 'surrogate' not in env.kwargs

    def test_plain_environment_receives_game_flags(self, fake_env_classes):
        game = make_bare_arcade(BLIT=False, SMOOTH_FRAMES=7,
                                SMOOTH_SUBDIV=3, ACTION_BAR=False)
        game._setup_env(None, '1s-d', 1)
        _, env = fake_env_classes[0]
        assert env._blit_enabled is False
        assert env.SMOOTH_TRAJ_FRAMES == 7
        assert env.SMOOTH_TRAJ_SUBDIV == 3
        assert env._action_bar_enabled is False

    def test_string_surrogate_selects_the_surrogate_backend(
            self, fake_env_classes):
        game = make_bare_arcade(SURROGATESIMULATOR='greens')
        game._setup_env(None, '1s-d', 1)
        tag, env = fake_env_classes[-1]
        assert tag == 'Env'
        assert env.kwargs['surrogate'] == 'greens'
        # flags are propagated on the string path too
        assert env._blit_enabled is game.BLIT
        assert env.SMOOTH_TRAJ_FRAMES == game.SMOOTH_FRAMES
        assert env._action_bar_enabled is game.ACTION_BAR

    def test_object_surrogate_uses_the_legacy_wrapper(self, fake_env_classes):
        sentinel = object()
        game = make_bare_arcade(SURROGATESIMULATOR=sentinel, NAGENTSTEPS=9)
        game._setup_env(None, '1s-d', 5)
        tag, env = fake_env_classes[-1]
        assert tag == 'EnvSurrogate'
        assert env.args[0] is sentinel
        assert env.args[1] == '1s-d'
        assert env.kwargs['MODELNAME'] == 'unittest'
        assert env.kwargs['_seed'] == 5
        assert env.kwargs['NAGENTSTEPS'] == 9
        # the legacy wrapper receives none of the blit/smooth flags
        assert not hasattr(env, '_blit_enabled')
        assert not hasattr(env, '_action_bar_enabled')

    def test_none_surrogate_is_not_treated_as_the_legacy_path(
            self, fake_env_classes):
        game = make_bare_arcade(SURROGATESIMULATOR=None)
        game._setup_env(None, '1s-d', 1)
        assert fake_env_classes[-1][0] == 'Env'


# --------------------------------------------------------------------------------------
# arcade.py -- game loop, time series and finalisation
# --------------------------------------------------------------------------------------


class TestArcadeGameLoop:
    """``_setup_game`` / ``_run_game_loop`` / ``_init_time_series`` /
    ``_update_time_series`` / ``_finalize_game`` orchestration.

    Every assertion re-derives the documented contract of the unit under test
    (accumulation rules, teardown rules, precedence) rather than recording
    whatever the code currently returns.
    """

    def test_setup_game_adopts_env_state_and_builds_agent(self, fake_agent):
        game = make_bare_arcade()
        game._setup_game()
        assert game.observations == [0.11, 0.22]
        assert game.done is False
        assert game.actionSpace == ['up', 'down', 'left', 'right', 'keep']
        assert game.success is False
        assert game.rewardTotal == 0.0
        assert len(fake_agent) == 1
        assert fake_agent[0].kwargs['actionSpace'] == game.actionSpace

    def test_continuous_action_space_is_materialised_as_indices(self, fake_agent):
        env = FakeActionEnv()
        env.actionType = 'continuous'
        game = make_bare_arcade(env=env)
        game._setup_game()
        assert game.actionSpace == [0, 1, 2, 3, 4]

    def test_run_game_loop_accumulates_reward_and_stops_on_done(self, fake_agent):
        env = FakeActionEnv(steps_before_done=2, step_reward=1.5)
        game = make_bare_arcade(env=env, NAGENTSTEPS=10)
        game._setup_game()
        game._run_game_loop()
        # loop broke as soon as the env was done
        assert env.steps_taken == 2
        assert game.rewardTotal == pytest.approx(3.0)
        assert game.done is True

    def test_run_game_loop_respects_the_step_budget(self, fake_agent):
        env = FakeActionEnv(steps_before_done=100, step_reward=1.0)
        game = make_bare_arcade(env=env, NAGENTSTEPS=4)
        game._setup_game()
        game._run_game_loop()
        assert env.steps_taken == 4
        assert game.rewardTotal == pytest.approx(4.0)

    def test_init_time_series_seeds_the_initial_observation(self, fake_agent):
        game = make_bare_arcade()
        game._init_time_series([0.99])
        ts = game.timeSeries
        assert sorted(ts) == sorted([
            'statesNormalized', 'stressesNormalized', 'rewards', 'doneFlags',
            'successFlags', 'heads', 'wellCoords', 'actions', 'trajectories'])
        assert ts['statesNormalized'] == [[0.99]]
        assert ts['rewards'] == [0.0]
        # not done yet -> success is unknown, recorded as -1
        assert ts['successFlags'] == [-1]
        assert ts['heads'] == ['HEADS_SENTINEL']
        assert ts['doneFlags'] == [False]
        assert ts['actions'] == []
        assert ts['trajectories'] == []

    def test_update_time_series_appends_one_entry_per_step(self, fake_agent):
        game = make_bare_arcade()
        game._init_time_series([0.99])
        game.done = True
        game._update_time_series(7.0, 'up')
        ts = game.timeSeries
        assert ts['rewards'] == [0.0, 7.0]
        assert ts['actions'] == ['up']
        assert ts['statesNormalized'][-1] == [0.11, 0.22]
        assert ts['stressesNormalized'][-1] == [0.33]
        assert ts['doneFlags'] == [False, True]
        # env.success is truthy -> recorded as 1
        assert ts['successFlags'] == [-1, 1]

    def test_update_time_series_records_failure_as_zero(self, fake_agent):
        env = FakeActionEnv()
        env.success = False
        game = make_bare_arcade(env=env)
        game._init_time_series([0.0])
        game.done = True
        game._update_time_series(1.0, 'keep')
        assert game.timeSeries['successFlags'] == [-1, 0]

    def test_update_time_series_records_unknown_success_as_minus_one(self, fake_agent):
        game = make_bare_arcade()
        game._init_time_series([0.0])
        game.done = False  # not finished yet
        game._update_time_series(1.0, 'keep')
        assert game.timeSeries['successFlags'][-1] == -1

    def test_finalize_game_reports_and_computes_runtime(self, fake_agent, capsys):
        game = make_bare_arcade(keepTimeSeries=True)
        game._init_time_series([0.0])
        game.timeSteps = 4
        game.rewardTotal = 42.0
        t0 = time.time() - 0.5

        game._finalize_game(verbose=True, t0=t0)

        out = capsys.readouterr().out
        assert 'won' in out
        assert '5 timesteps' in out  # timeSteps + 1
        assert '42 points' in out
        assert game.success is True
        assert game.timeSeries['trajectories'] == 'TRAJECTORIES_SENTINEL'
        assert game.runtime >= 0.0

    def test_finalize_game_reports_a_loss_without_surrogate_prefix(
            self, fake_agent, capsys):
        env = FakeActionEnv()
        env.success = False
        game = make_bare_arcade(env=env)
        game.timeSteps = 0
        game.rewardTotal = -3.0

        game._finalize_game(verbose=True, t0=time.time())

        out = capsys.readouterr().out
        assert 'lost' in out
        assert 'surrogate' not in out

    def test_finalize_game_prefixes_surrogate_when_enabled(self, fake_agent, capsys):
        game = make_bare_arcade(SURROGATESIMULATOR='greens')
        game.timeSteps = 0
        game.rewardTotal = 1.0

        game._finalize_game(verbose=True, t0=time.time())

        assert 'surrogate game' in capsys.readouterr().out

    def test_finalize_game_tears_down_the_continuous_single_cell_env(
            self, fake_agent):
        env = FakeActionEnv()
        env.ENVTYPE = '0s-c'
        game = make_bare_arcade(env=env)
        game.timeSteps = 0
        game.rewardTotal = 0.0

        game._finalize_game(verbose=False, t0=time.time())

        assert env.teardown_called is True

    def test_finalize_game_does_not_tear_down_other_envtypes(self, fake_agent):
        env = FakeActionEnv()
        env.ENVTYPE = '1s-d'
        game = make_bare_arcade(env=env)
        game.timeSteps = 0
        game.rewardTotal = 0.0

        game._finalize_game(verbose=False, t0=time.time())

        assert env.teardown_called is False

    def test_finalize_game_waits_when_manual_control_is_enabled(
            self, fake_agent, monkeypatch):
        slept = []
        monkeypatch.setattr('flopyarcade.arcade.sleep',
                            lambda seconds: slept.append(seconds))
        game = make_bare_arcade(MANUALCONTROL=True)
        game.timeSteps = 0
        game.rewardTotal = 0.0

        game._finalize_game(verbose=False, t0=time.time())

        # documents the existing pause without actually waiting for it
        assert slept == [5]

    def test_play_returns_total_reward_when_requested(self, fake_agent,
                                                      monkeypatch):
        """``play`` adopts the constructed env and returns accumulated reward."""
        env = FakeActionEnv(steps_before_done=2, step_reward=2.0)
        monkeypatch.setattr('flopyarcade.arcade.FloPyEnv',
                            lambda *args, **kwargs: env)
        game = make_bare_arcade(NAGENTSTEPS=5)
        assert game.play(returnReward=True) == pytest.approx(4.0)
        assert env.steps_taken == 2


# --------------------------------------------------------------------------------------
# play_split.py -- key routing and P2 action resolution
# --------------------------------------------------------------------------------------

from flopyarcade.play_split import (  # noqa: E402
    LEFT_KEYS,
    P2_MODE_LABELS,
    RIGHT_KEYS,
    SplitScreenGame,
)


class FakeKey:
    """Minimal stand-in for a matplotlib ``key_press_event`` payload."""

    def __init__(self, key):
        self.key = key


class FakeActionSpace(list):
    """Gymnasium-like membership container for ``action in env.actionSpace``."""

    def __init__(self, *actions):
        super().__init__(actions)


class FakeSplitEnv:
    """Stub exposing exactly what ``play_split`` routing reads: ``actionSpace``.

    The real object is a ``FloPyEnv``; the routing methods under test only ever
    touch ``env.actionSpace`` for membership tests, so nothing else is faked.
    """

    def __init__(self, *actions):
        self.actionSpace = FakeActionSpace(*actions)



def bare_split(p2_mode='human'):
    """Construct ``SplitScreenGame`` without touching flopy, matplotlib or disk.

    Only the pure routing methods are under test, so the instance is created
    via ``object.__new__`` and given exactly the attributes those methods read.
    """
    game = object.__new__(SplitScreenGame)
    game.p2_mode = p2_mode
    game._pending_left = None
    game._pending_right = None
    game._p2_actions = None
    game._p2_model_loaded = None
    game.envs = [FakeSplitEnv('up', 'down', 'left', 'right', 'keep'),
                 FakeSplitEnv('up', 'down', 'left', 'right', 'keep')]
    return game


class TestSplitScreenKeyRouting:
    """``_capture_key`` / ``_resolve_action`` route input to the right player.

    The contract is: WASD belongs to P1 only, arrows belong to P2 only *while
    P2 is human*, an unbound key is dropped, and consuming an action clears it
    so it cannot be replayed on the following step.
    """

    def test_wasd_routes_to_left_player(self):
        game = bare_split()
        for key, expected in [('w', 'up'), ('a', 'left'), ('s', 'down'),
                              ('d', 'right'), (' ', 'keep')]:
            g = bare_split()
            g._capture_key(FakeKey(key))
            assert g._pending_left == expected
            assert g._pending_right is None

    def test_arrows_route_to_right_player_only_in_human_mode(self):
        human = bare_split('human')
        human._capture_key(FakeKey('up'))
        assert human._pending_right == 'up'

        for mode in ('replay', 'policy'):
            g = bare_split(mode)
            g._capture_key(FakeKey('up'))
            assert g._pending_right is None, mode

    def test_unbound_key_is_ignored(self):
        game = bare_split()
        game._capture_key(FakeKey('q'))
        assert game._pending_left is None
        assert game._pending_right is None

    def test_resolve_left_consumes_the_pending_key(self):
        game = bare_split()
        game._capture_key(FakeKey('d'))
        assert game._resolve_action(0) == 'right'
        assert game._pending_left is None
        # consumed -> next step falls back to keep
        assert game._resolve_action(0) == 'keep'

    def test_resolve_left_without_input_is_keep(self):
        assert bare_split()._resolve_action(0) == 'keep'

    def test_resolve_left_maps_an_out_of_space_action_to_keep(self):
        game = bare_split()
        game._pending_left = 'diagonal'
        assert game._resolve_action(0) == 'keep'

    def test_resolve_right_delegates_to_p2_mode_handler(self):
        game = bare_split()
        calls = []
        game._get_p2_action = lambda step, obs: calls.append((step, obs)) or 'up'
        assert game._resolve_action(1, 3, [0.5]) == 'up'
        assert calls == [(3, [0.5])]


class TestSplitScreenP2Action:
    """``_get_p2_action`` implements one branch per configured P2 mode."""

    def test_human_mode_replays_a_pending_arrow_once(self):
        game = bare_split('human')
        game._pending_right = 'left'
        assert game._get_p2_action(0, None) == 'left'
        assert game._pending_right is None

    def test_human_mode_defaults_to_keep_without_input(self):
        assert bare_split('human')._get_p2_action(0, None) == 'keep'

    def test_human_mode_maps_an_out_of_space_action_to_keep(self):
        game = bare_split('human')
        game._pending_right = 'teleport'
        assert game._get_p2_action(0, None) == 'keep'

    def test_replay_mode_reads_the_scripted_action_by_step(self):
        game = bare_split('replay')
        game._p2_actions = ['up', 'down']
        assert game._get_p2_action(0, None) == 'up'
        assert game._get_p2_action(1, None) == 'down'

    def test_replay_mode_past_the_end_of_the_script_is_keep(self):
        game = bare_split('replay')
        game._p2_actions = ['up']
        assert game._get_p2_action(5, None) == 'keep'

    def test_replay_mode_without_a_script_is_keep(self):
        assert bare_split('replay')._get_p2_action(0, None) == 'keep'

    def test_policy_mode_picks_the_argmax_of_the_model(self):
        import numpy as np

        game = bare_split('policy')

        class FakeSession:
            def predict_on_batch(self, batch):
                assert np.asarray(batch).ndim == 2, 'observation must be batched'
                return np.array([[0.1, 0.7, 0.2, 0.0, 0.0]])

        game._p2_model_loaded = FakeSession()
        assert game._get_p2_action(0, [0.1, 0.2]) == 'down'

    def test_policy_mode_without_a_loaded_model_is_keep(self):
        assert bare_split('policy')._get_p2_action(0, [0.1]) == 'keep'

    def test_unknown_mode_falls_back_to_keep(self):
        game = bare_split('nonsense')
        assert game._get_p2_action(0, None) == 'keep'


class TestSplitScreenLabelTable:
    """The P2 label table documents every supported mode and nothing else."""

    def test_every_mode_has_a_label(self):
        assert set(P2_MODE_LABELS) == {'human', 'replay', 'policy'}

    def test_key_tables_are_disjoint(self):
        assert not (set(LEFT_KEYS) & set(RIGHT_KEYS))

    def test_tables_map_only_onto_real_action_names(self):
        actions = {'up', 'down', 'left', 'right', 'keep'}
        assert set(LEFT_KEYS.values()) <= actions
        assert set(RIGHT_KEYS.values()) <= actions


# --------------------------------------------------------------------------------------
# play.py -- argument helpers
# --------------------------------------------------------------------------------------

from flopyarcade.play import (  # noqa: E402
    has_arguments,
    str_to_bool as play_str_to_bool,
)


class TestPlayStrToBool:
    """``play.str_to_bool`` maps the documented spellings and rejects the rest."""

    @pytest.mark.parametrize('value', [True, False])
    def test_bools_pass_through_unchanged(self, value):
        assert play_str_to_bool(value) is value

    @pytest.mark.parametrize('value', ['false', 'F', '0', 'No', 'n'])
    def test_falsey_spellings(self, value):
        assert play_str_to_bool(value) is False

    @pytest.mark.parametrize('value', ['true', 'T', '1', 'YES', 'y'])
    def test_truthy_spellings(self, value):
        assert play_str_to_bool(value) is True

    @pytest.mark.parametrize('value', ['', 'maybe', '2', 'trueish'])
    def test_invalid_spellings_raise(self, value):
        with pytest.raises(ValueError):
            play_str_to_bool(value)


class TestHasArguments:
    """``play.has_arguments`` reports whether any value differs from its default.

    Help actions are skipped explicitly, so ``--help`` must not be mistaken for
    a user-supplied setting.
    """

    @staticmethod
    def _parser():
        from argparse import ArgumentParser

        parser = ArgumentParser()
        parser.add_argument('--envtype', default='3s-d')
        parser.add_argument('--ngames', default=100, type=int)
        parser.add_argument('--saveplot', default=False, type=play_str_to_bool)
        return parser

    def test_defaults_count_as_no_arguments(self):
        args = self._parser().parse_args([])
        assert has_arguments(self._parser(), args) is False

    def test_one_changed_value_counts_as_arguments(self):
        args = self._parser().parse_args(['--ngames', '3'])
        assert has_arguments(self._parser(), args) is True

    def test_help_flag_is_not_an_argument(self):
        from argparse import ArgumentParser

        # a parser whose only extra entry is the built-in help action
        parser = ArgumentParser(add_help=False)
        parser.add_argument('--envtype', default='3s-d')
        parser.add_argument('--help', action='help')
        args = parser.parse_known_args([])[0]
        # unchanged values plus a help action -> still no user arguments
        assert has_arguments(parser, args) is False

    def test_a_help_flag_explicitly_given_is_still_skipped(self):
        from argparse import ArgumentParser

        parser = ArgumentParser(add_help=False)
        parser.add_argument('--ngames', default=100, type=int)
        parser.add_argument('--help', action='help')
        args = parser.parse_known_args(['--ngames', '100'])[0]
        assert has_arguments(parser, args) is False
