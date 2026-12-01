use crate::equity::compute_equity;
use crate::eval::{BoardTexture, HandCategory, HandFeatures};
use crate::protocol::{ChosenAction, Street};
use crate::solver::{DecisionContext, DecisionOutput};

pub fn decide_v6(ctx: &DecisionContext<'_>) -> DecisionOutput {
    let mut eligible_context = ctx.clone();
    let hero_maximum_bet = ctx.hero_bet_street + ctx.hero_stack;
    let inaccessible_chips: i64 = ctx
        .villains
        .iter()
        .map(|villain| villain.bet_street)
        .chain(ctx.folded_bets.iter().copied())
        .map(|bet_street| (bet_street - hero_maximum_bet).max(0))
        .sum();
    eligible_context.pot = (ctx.pot - inaccessible_chips).max(0);
    for villain in &mut eligible_context.villains {
        villain.bet_street = villain.bet_street.min(hero_maximum_bet);
    }
    if let Some(call_amount) = &mut eligible_context.legal.call_amount {
        *call_amount = (*call_amount).min(ctx.hero_stack);
    }
    let to_call = eligible_context.legal.to_call();
    let betting_closed = !ctx.villains.is_empty()
        && ctx.villains.iter().all(|villain| villain.stack == 0);
    if ctx.street != Street::Preflop
        && ctx.villains.len() == 1
        && (betting_closed || to_call >= ctx.hero_stack)
    {
        let ranges: Vec<_> = ctx.villains.iter().map(|villain| villain.range).collect();
        let report = compute_equity(ctx.hole, ctx.board, &ranges, ctx.seed);
        let ev_chips = report.equity_vs_range * (eligible_context.pot + to_call) as f64
            - to_call as f64;
        let action = if to_call == 0 {
            ChosenAction::Check
        } else if ev_chips > 0.0 {
            ChosenAction::Call
        } else {
            ChosenAction::Fold
        };
        return DecisionOutput {
            action: action.sanitize(&ctx.legal),
            ev_chips: ev_chips.max(0.0),
            equity: report.equity_vs_range,
            reason: format!(
                "v6_showdown(pot={},excluded={},call={},ev={:.0})",
                eligible_context.pot, inaccessible_chips, to_call, ev_chips
            ),
        };
    }
    let mut decision = crate::solver_v5::decide_v5(&eligible_context);
    decision.action = decision.action.sanitize(&ctx.legal);
    decision.reason = decision.reason.replace("v5_", "v6_");
    decision
}

pub(crate) fn is_strong_value(features: &HandFeatures, texture: &BoardTexture) -> bool {
    match features.category {
        Some(HandCategory::TwoPair) => !features.is_board_two_pair_only,
        Some(HandCategory::Trips) => !features.is_board_trips_only,
        Some(category) if category >= HandCategory::Straight => true,
        Some(HandCategory::OnePair) => {
            !texture.is_four_flush
                && !texture.four_straight
                && (features.is_overpair || features.is_top_pair_good_kicker)
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cards::Card;
    use crate::opponent::OpponentModel;
    use crate::protocol::{LegalActions, Position, Street};
    use crate::range::RangeBelief;
    use crate::solver::{StrategyVersion, VillainState};

    fn cards(text: &str) -> Vec<Card> {
        text.as_bytes()
            .chunks(2)
            .map(|chunk| Card::parse(std::str::from_utf8(chunk).unwrap()).unwrap())
            .collect()
    }

    #[test]
    fn unmatched_shove_does_not_buy_impossible_pot_odds() {
        let board = cards("4dAc3h");
        let hole = cards("KsQh");
        let range = RangeBelief::uniform();
        let mut context = DecisionContext {
            hand_id: "unmatched_shove",
            street: Street::Flop,
            hole: [hole[0], hole[1]],
            board: &board,
            hero_pos: Position::Bb,
            hero_stack: 4925,
            hero_bet_street: 0,
            pot: 238269,
            folded_bets: Vec::new(),
            big_blind: 20,
            legal: LegalActions {
                can_fold: true,
                can_check: false,
                call_amount: Some(4925),
                raise_bounds: None,
                all_in_amount: None,
            },
            villains: vec![VillainState {
                seat: 1,
                stack: 0,
                bet_street: 237750,
                pos: Position::Btn,
                is_aggressor: true,
                model: OpponentModel::infer(None, None),
                range: &range,
            }],
            preflop_raises: 2,
            preflop_limpers: 0,
            street_raises: 1,
            hero_was_aggressor_prev_street: true,
            players_behind_to_act: 0,
            hero_range: None,
            strategy: StrategyVersion::V6EligiblePot,
            cfr_iters: 160,
            seed: 2026,
        };
        let oversized = decide_v6(&context);
        context.pot = 5444;
        context.villains[0].bet_street = 4925;
        let matched = decide_v6(&context);
        assert_eq!(oversized.action, ChosenAction::Fold);
        assert_eq!(oversized.action, matched.action);
        assert_eq!(oversized.ev_chips, matched.ev_chips);
        context.hole = [Card::parse("As").unwrap(), Card::parse("Ah").unwrap()];
        assert_eq!(decide_v6(&context).action, ChosenAction::Call);

        use rand::seq::SliceRandom;
        use rand_xoshiro::rand_core::SeedableRng;
        let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(707);
        let mut deck: Vec<Card> = (0..52).map(Card::from_index).collect();
        let mut expected_gain = 0.0;
        context.pot = 238269;
        context.villains[0].bet_street = 237750;
        for _ in 0..512 {
            deck.shuffle(&mut rng);
            let river_context = DecisionContext {
                board: &deck[2..7],
                hole: [deck[0], deck[1]],
                street: Street::River,
                cfr_iters: 0,
                ..context.clone()
            };
            let old = crate::solver_v5::decide_v5(&river_context);
            let new = decide_v6(&river_context);
            let call_ev = new.equity * 10369.0 - 4925.0;
            let old_ev = if old.action == ChosenAction::Call { call_ev } else { 0.0 };
            let new_ev = if new.action == ChosenAction::Call { call_ev } else { 0.0 };
            assert!((new_ev - call_ev.max(0.0)).abs() < 1e-6);
            expected_gain += new_ev - old_ev;
        }
        assert!(expected_gain > 100_000.0);
        println!("Unmatched-shove benchmark: {:.1} expected chips saved per decision", expected_gain / 512.0);
    }

    #[test]
    fn board_pairs_do_not_unlock_strong_value_sizing() {
        for (hole, board, expected) in [
            ("KsQh", "AcAd4s4c", false),
            ("8s8h", "AcAd4s2c", true),
            ("KsQh", "AcAdAh4c", false),
            ("AsKh", "AcKd4s2c", true),
            ("4s4h", "Ac4d2s", true),
        ] {
            let hole = cards(hole);
            let board = cards(board);
            let texture = BoardTexture::analyze(&board);
            let features = HandFeatures::analyze([hole[0], hole[1]], &board, &texture);
            assert_eq!(is_strong_value(&features, &texture), expected);
        }
    }
}
