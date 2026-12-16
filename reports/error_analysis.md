[← Benchmark overview](../README.md) · [Run metrics](benchmark_runs.json) · [Analysis code](analyze_errors.py)

# Paired error analysis at rank 16

A **fix** turns a wrong few-shot prediction into a correct one. A **regression** turns a correct prediction into an error. Both methods see the same demonstrations in the same order.

Each row pools 3,080 test queries across three matched seeds. The same query contributes once per seed. Invalid calls count as errors.

| Examples per intent | Both correct | Fixes | Regressions | Both wrong | Net accuracy change |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 6,348 | 409 | 446 | 2,037 | -0.40 pp |
| 4 | 7,329 | 564 | 201 | 1,146 | +3.93 pp |
| 8 | 7,811 | 410 | 131 | 888 | +3.02 pp |

## Five most common confusions per budget

Counts refer to the combined model. Each pair is directional and excludes invalid calls.

### 1 example per intent

**2,454** wrong intents · **29** invalid calls

| Expected intent | Predicted intent | Count |
| --- | --- | ---: |
| `get_physical_card` | `passcode_forgotten` | 53 |
| `fiat_currency_support` | `supported_cards_and_currencies` | 49 |
| `Refund_not_showing_up` | `request_refund` | 44 |
| `pending_transfer` | `transfer_timing` | 39 |
| `card_payment_wrong_exchange_rate` | `wrong_exchange_rate_for_cash_withdrawal` | 37 |

### 4 examples per intent

**1,342** wrong intents · **5** invalid calls

| Expected intent | Predicted intent | Count |
| --- | --- | ---: |
| `transfer_into_account` | `top_up_by_bank_transfer_charge` | 32 |
| `direct_debit_payment_not_recognised` | `card_payment_not_recognised` | 26 |
| `card_delivery_estimate` | `card_arrival` | 25 |
| `declined_transfer` | `declined_card_payment` | 23 |
| `pending_top_up` | `top_up_failed` | 21 |

### 8 examples per intent

**1,019** wrong intents · **0** invalid calls

| Expected intent | Predicted intent | Count |
| --- | --- | ---: |
| `card_delivery_estimate` | `card_arrival` | 29 |
| `beneficiary_not_allowed` | `failed_transfer` | 24 |
| `card_payment_not_recognised` | `compromised_card` | 23 |
| `transfer_into_account` | `top_up_by_bank_transfer_charge` | 23 |
| `top_up_by_bank_transfer_charge` | `transfer_fee_charged` | 21 |
