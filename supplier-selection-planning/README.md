# Ordering and carrier allocation with uncertain supply

A 24-week procurement study for Problem C of the 2021 China Undergraduate Mathematical Contest in Modeling. Undergraduate training project, 2023.

[Read PDF](https://teamfan.github.io/undergraduate-modeling-projects/supplier-planning.pdf) · [GitHub](report/main.pdf) · [LaTeX](report/main.tex) · [Order workbook](results/附件A%20订购方案数据结果.xlsx) · [Carrier workbook](results/附件B%20转运方案数据结果.xlsx) · [Weekly reservations](results/reservations.csv)

The plant produces 28,200 m³ each week. It starts with two weeks of stock and aims to keep at least that amount at every weekly close. A supplier can ship more or less than the order. The plant buys what is shipped and adds only what arrives after transit to its stock. The carrier workbook assigns the booked quantities. At dispatch, loads follow the same priorities using the realised shipments.

## Decisions

1. **Supplier ranking.** The [leading 50](results/q1_top50.csv) account for 98.8% of expected gross product at four-week capacity. The highest-ranked supplier, S374, has only one order near that volume. Its capacity estimate falls from 3,618 to 30 m³ when a second disjoint four-week run is required.
2. **Supplier count and orders.** On three sets of 4,096 design paths, no 17 suppliers can meet the stock target on 95% of each set. Exactly 44 portfolios of 18 can. The integer schedule for the selected portfolio attains 95.70–96.06% service on fresh draws. For these 18 suppliers the schedule costs 5.13% above a lower bound for arbitrary fixed orders. The lowest simultaneous 95% confidence bound on service is 95.46% across the three fitted laws.
3. **Material choice.** Filling A orders first reduces shipped volume by 5.3–6.5% versus targeting purchase cost over the same pool. The purchase bill rises for the order-size distribution and falls for pooled and calendar draws. The report prices the difference in closing inventories and calculates break-even freight rates.
4. **Production.** The 38,000 m³ schedule maintains the reserve on at least 97.05% of fresh paths. Requiring two observed runs at each supplier's limit leads to a [29,000 m³ schedule](results/repeat_orders.csv) with at least 96.79% service. The two decisions require different opening stocks and commitments.

## Evidence

The [contest archive](https://www.mcm.edu.cn/html_cn/node/90d223833c1eb50f899aa096a66c6896.html) contains the problem, the two input files and the A and B forms. The data in this folder cover 402 suppliers and eight carriers for 240 weeks. The last 48 weeks supply 2,873 observations for testing forecasts at 50–100% of each supplier's estimated capacity. Conditioning on order size and imposing monotone quantiles reduces mean absolute error from 5.62 to 3.78 m³ of product equivalent.

The service comparisons use 102,400 simulated paths per supply law. One draws pooled delivery ratios, a second conditions on order quantity, and a third replays shared four-week blocks. Each policy sees the same draws within a comparison. The service intervals measure simulation variability. Historical evidence for sustained capacity is a separate source of uncertainty.

| Question | Results |
|---|---|
| How predictable is a shipment? | [Chronological scores](results/forecast.csv), [weekly loss sums](results/forecast_weeks.csv), [order support](results/support.csv) |
| Which portfolios qualify? | [Search counts](results/portfolios.csv), [order profiles and bounds](results/profiles.csv) |
| Can the plant expand? | [Full-order ceilings](results/net_capacity.csv), [persistence](results/persistence.csv), [two-run stocks](results/repeat_inventory.csv) |
| How much reaches the plant? | [Nominal stock ledger](results/inventory.csv), [feedback policies](results/feedback.csv), [service](results/service.csv), [paired differences](results/paired.csv) |

## Computation

Run from this folder with the packages in [the repository environment](../requirements.txt). The first two commands produce the ranking and gross-shipment benchmarks. The other commands use the contest data and the committed fractional benchmark in `results/q2_order_plan.csv`.

```bash
python code/run_all.py
python code/supplementary.py
python code/planning.py
python code/support.py
python code/feedback.py
python code/service.py
python -m unittest discover -s code
latexmk -cd -pdf report/main.tex
```

The workbook sheets correspond to questions 2, 3 and 4. Each supplier row in A contains 24 orders. Each week in B occupies eight columns in carrier order T1 to T8. Empty cells denote zero. The tests compare the forms, row and column totals, order limits and transport assignments against the integer schedules. In the carrier form, column GL sums all 192 allocations in each row.
