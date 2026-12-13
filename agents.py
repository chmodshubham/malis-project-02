"""Agents for Fishing Trip (MALIS, Project 2).

This file is a skeleton. Write all your agents in it.

Do NOT modify the class LearningAgent nor the function sail(): they define how
every learning agent interacts with the simulator, and they are used to run
your agents during grading.

Planning (Part II)
------------------
A planner reads the model of the bay (bay.states(), bay.model(), see trip.py)
and computes the best action for every state. It does not sail.

    planner = BestPlan()
    planner.solve(bay)
    value, cells = bay.evaluate(planner.act)
    bay.show(cells)

Learning (Parts III and IV)
---------------------------
A learning agent only sails. For every day, sail(agent, bay) calls:

    action = agent.choose(state)                      at the first hour
    agent.update(state, action, reward, next_state, next_action, done)
                                                      after every hour

next_action is the action the agent has already chosen for the next hour, with
choose(next_state). It is None at the end of the day.

When done is True, the day is over: next_state is the end of the day (hour 12,
or the wreck in the stormy bay). It has no future, so it has no value: do not
look it up in your tables (they only have hours 0 to 11). An agent only learns
through update(). It must not use bay.model() or bay.average_catch.

Example
-------
    from trip import FishingTrip
    from agents import RandomAgent, sail

    bay = FishingTrip(team=TEAM)
    agent = RandomAgent(seed=0)
    totals = sail(agent, bay, days=100)               # catch of each day
"""
import numpy as np

from trip import HOURS, N_ACTIONS, SIZE

# ---------------------------------------------------------------------------
# Provided: do not modify
# ---------------------------------------------------------------------------


class LearningAgent:
    """Base class for the agents of Parts III and IV.

    Parameters
    ----------
    gamma : float
        Discount factor (1.0: no discount).
    seed : int or None
        Seed of the agent's own random generator, self.rng. Use self.rng for
        any random decision, so that results can be reproduced.

    self.day counts the days already sailed (sail() increases it). Use it, for
    instance, to make the exploration change over the days.
    """

    def __init__(self, gamma=1.0, seed=None):
        self.gamma = gamma
        self.rng = np.random.default_rng(seed)
        self.day = 0

    def choose(self, state):
        """Return the action for state (hour, x, y), an int between 0 and 4."""
        raise NotImplementedError

    def update(self, state, action, reward, next_state, next_action, done):
        """Called after every hour with what happened."""

    def greedy(self, state):
        """Best action for state according to what the agent learned, without
        exploration. Used to draw the learned route with bay.evaluate(agent.greedy)."""
        raise NotImplementedError


def sail(agent, bay, days):
    """Sail days days of bay with agent, which keeps learning from one day to the next.

    Returns a numpy array with the catch of each day (kg).
    """
    totals = np.zeros(days)
    for d in range(days):
        state = bay.reset()
        action = int(agent.choose(state))
        done = False
        while not done:
            next_state, reward, done = bay.step(action)
            next_action = None if done else int(agent.choose(next_state))
            agent.update(state, action, reward, next_state, next_action, done)
            state, action = next_state, next_action
        totals[d] = bay.total
        agent.day += 1
    return totals


# ---------------------------------------------------------------------------
# Provided example agent (baseline)
# ---------------------------------------------------------------------------


class RandomAgent(LearningAgent):
    """Chooses an action uniformly at random every hour. Learns nothing."""

    def choose(self, state):
        return int(self.rng.integers(N_ACTIONS))

    def greedy(self, state):
        return 4


# ---------------------------------------------------------------------------
# Your planner (Part II)
# ---------------------------------------------------------------------------


class BestPlan:
    """Task 5: the best plan, computed backwards from the last hour of the day.

    solve(bay) fills self.value and self.policy, two numpy arrays of shape
    (HOURS, SIZE, SIZE): for every state (hour, x, y), the best expected catch
    from that state to the end of the day, and the action that achieves it.

    bay.model(state, action) returns (next_state, reward, done). When done is
    True, the day is over after this action: nothing more can be caught, and
    next_state (hour 12) is not in the arrays.
    """

    def __init__(self):
        self.value = np.zeros((HOURS, SIZE, SIZE))
        self.policy = np.zeros((HOURS, SIZE, SIZE), dtype=int)

    # One backward pass over the hours fills both arrays. Sorting bay.states()
    # in reverse visits hour 11 first and hour 0 last, so the value of the next
    # hour is always known. Both arrays are cleared first, to allow a second bay.
    def solve(self, bay):
        self.value.fill(0.0)
        self.policy.fill(0)
        for t, x, y in sorted(bay.states(), reverse=True):
            returns = np.empty(N_ACTIONS)
            for a in range(N_ACTIONS):
                (nt, nx, ny), reward, done = bay.model((t, x, y), a)
                returns[a] = reward if done else reward + self.value[nt, nx, ny]
            best = int(np.argmax(returns))
            self.policy[t, x, y] = best
            self.value[t, x, y] = returns[best]

    def act(self, state):
        """Best action for state (hour, x, y)."""
        t, x, y = state
        return int(self.policy[t, x, y])


# ---------------------------------------------------------------------------
# Your learning agents (Parts III and IV)
# ---------------------------------------------------------------------------


class QLearningAgent(LearningAgent):
    """Task 8: Q-learning.

    Note: np.argmax returns the first of several equal values. When actions
    are tied (for instance, a table full of zeros), it always picks action 0.

    Note: without discount (gamma = 1), Q(state, action) estimates the catch
    from that state until night, not the catch of a single hour.

    Memory: q, one estimate per state and action, of shape
    (HOURS, SIZE, SIZE, N_ACTIONS). Nothing else, and never the model.

    Choice: epsilon-greedy. A uniformly random action with probability epsilon,
    otherwise the best action known for this state, ties broken at random.

    Parameters
    ----------
    alpha : float in (0, 1]
        Step size: the share of the gap between target and estimate taken each
        hour.
    epsilon : float in [0, 1]
        Probability of exploring instead of taking the best known action.
    q0 : float
        Value every entry starts at, in kg.
    decay : float or None
        None keeps epsilon fixed. A number d shrinks it over the days, as
        epsilon / (1 + day / d).
    """

    # Every entry starts at q0, which is what makes an untried action look
    # better than a tried one. super().__init__ sets gamma, self.rng and
    # self.day, the count of days already sailed.
    def __init__(self, alpha=0.1, epsilon=0.1, q0=50.0, gamma=1.0, seed=None, decay=None):
        super().__init__(gamma=gamma, seed=seed)
        self.alpha = alpha
        self.epsilon = epsilon
        self.decay = decay
        self.q = np.full((HOURS, SIZE, SIZE, N_ACTIONS), float(q0))

    # Explore with probability epsilon, otherwise take the best action learned
    # so far. With decay set, epsilon shrinks as the days pass, which is the
    # schedule of Task 12.
    def choose(self, state):
        epsilon = self.epsilon
        if self.decay is not None:
            epsilon /= 1 + self.day / self.decay
        if self.rng.random() < epsilon:
            return int(self.rng.integers(N_ACTIONS))
        return self.greedy(state)

    # One Q-learning step on the single entry for the state and action taken.
    # done means the day ended with this action, so next_state has no value.
    def update(self, state, action, reward, next_state, next_action, done):
        t, x, y = state
        target = reward if done else reward + self.gamma * self.q[next_state].max()
        self.q[t, x, y, action] += self.alpha * (target - self.q[t, x, y, action])

    # Best action for a state, with ties broken at random: np.argmax would
    # return action 0, north, for every state the agent has not touched yet.
    def greedy(self, state):
        values = self.q[state]
        return int(self.rng.choice(np.flatnonzero(values == values.max())))


class SARSAAgent(QLearningAgent):
    """Tasks 11 and 12: SARSA.

    Only the target of the update differs from QLearningAgent: the table, the
    epsilon-greedy choice and the parameters are inherited unchanged.
    """

    # One SARSA step. The target uses next_action, the action already chosen
    # for the next hour, where Q-learning takes the best one. done means the
    # day ended here, so the target is the reward alone.
    def update(self, state, action, reward, next_state, next_action, done):
        t, x, y = state
        target = reward if done else reward + self.gamma * self.q[next_state][next_action]
        self.q[t, x, y, action] += self.alpha * (target - self.q[t, x, y, action])
