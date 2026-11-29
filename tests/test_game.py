import unittest

from poker_lab.game import CARDS, DEALS, INFO_KEYS, Observation, State, action_names


class RulesTests(unittest.TestCase):
    def test_tree_contains_only_legal_complete_hands(self):
        endings = set()

        def walk(state):
            if state.terminal:
                endings.add(state.history)
                return
            for action in ("p", "b"):
                walk(state.apply(action))

        walk(State(("J", "Q")))
        self.assertEqual(endings, {"pp", "bp", "bb", "pbp", "pbb"})

    def test_payoffs_match_independent_chip_accounting_for_every_deal(self):
        for cards in DEALS:
            for history in ("pp", "bp", "bb", "pbp", "pbb"):
                with self.subTest(cards=cards, history=history):
                    contributed = [1, 1]
                    outstanding_bet = False
                    winner = None
                    for i, action in enumerate(history):
                        seat = i % 2
                        if action == "b":
                            contributed[seat] += 1
                            outstanding_bet = not outstanding_bet
                        elif outstanding_bet:
                            winner = 1 - seat
                    if winner is None:
                        winner = max((0, 1), key=lambda seat: CARDS.index(cards[seat]))
                    expected = [-chips for chips in contributed]
                    expected[winner] += sum(contributed)
                    state = State(cards, history)
                    self.assertEqual([state.payoff(0), state.payoff(1)], expected)
                    self.assertEqual(sum(expected), 0)

    def test_information_sets_hide_opponent_card(self):
        for history in ("", "p", "b", "pb"):
            player = len(history) % 2
            cards_a = ("Q", "J") if player == 0 else ("J", "Q")
            cards_b = ("Q", "K") if player == 0 else ("K", "Q")
            obs_a = State(cards_a, history).observe()
            obs_b = State(cards_b, history).observe()
            self.assertEqual(obs_a, obs_b)
            self.assertEqual(set(vars(obs_a)), {"player", "card", "history"})
        self.assertEqual(len(set(INFO_KEYS)), 12)

    def test_action_meanings_depend_on_outstanding_bet(self):
        self.assertEqual(action_names(""), ("check", "bet"))
        self.assertEqual(action_names("p"), ("check", "bet"))
        self.assertEqual(action_names("b"), ("fold", "call"))
        self.assertEqual(action_names("pb"), ("fold", "call"))

    def test_illegal_deals_histories_and_actions_are_rejected(self):
        for cards in (("K", "K"), ("A", "K"), ("J",)):
            with self.assertRaises(ValueError):
                State(cards)
        for history in ("bbb", "ppb", "x"):
            with self.assertRaises(ValueError):
                State(("J", "K"), history)
        with self.assertRaises(ValueError):
            State(("J", "K")).apply("raise")
        with self.assertRaises(ValueError):
            Observation(1, "J", "")

    def test_terminal_state_cannot_act_and_live_state_cannot_pay(self):
        terminal = State(("J", "K"), "pp")
        for operation in (lambda: terminal.apply("b"), terminal.observe):
            with self.assertRaises(ValueError):
                operation()
        with self.assertRaises(ValueError):
            State(("J", "K")).payoff()


if __name__ == "__main__":
    unittest.main()
