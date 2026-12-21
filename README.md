# User Disengagement and Personalization in a Short-Video Feed

Which viewing behaviors predict whether users will return, and which users get better recommendations from personalization? This project uses [KuaiRand-Pure](https://kuairand.com/), a public dataset of anonymized Kuaishou video exposures and engagement signals, to study both questions and design a follow-up experiment.

**Start with the [product report](reports/final_report.md)** for the findings, the proposed intervention, and the launch criteria. The pipeline uses Python and scikit-learn to build behavioral features, score non-return risk, and compare recommendation approaches.

## Results

| Question | Result |
| --- | --- |
| Who returned? | 85.8% of users in the lowest early-activity quartile reappeared in the later standard logs, versus 99.8% in the highest quartile. |
| Can behavior rank users by risk? | Random forest reached 0.233 average precision versus a 0.046 prevalence baseline, with 0.867 ROC-AUC. Flagging the highest-risk 10% captured 50.7% of disengaged users at 23.2% precision. |
| Did personalization improve offline ranking? | SVD matrix factorization increased Hit Rate@10 from 17.6% to 22.7% and NDCG@10 from 0.0368 to 0.0431 against a popularity baseline. Gains were strongest among users with more early activity. |

## How the Analysis Works

1. **Retention and risk.** Build cohorts from 26,210 users in the early standard logs. Define disengagement as having no recorded event in the later standard logs. Build features from early behavior only, including recency, frequency, watch intensity, and content diversity. Compare logistic regression, random forest, and histogram gradient boosting on a stratified user holdout within the same pair of calendar windows.
2. **Recommendation.** Train popularity and SVD models on early positive interactions and evaluate against later positive interactions. Compare ranking quality by early activity level. Users without later positives are outside this evaluation, including fully disengaged users.
3. **Experiment.** Propose a user-level A/B test of a personalized feed for elevated-risk users with enough interaction history. Use seven-day return as the primary outcome and monitor negative feedback and content concentration.

## How to Interpret the Results

Observed non-return is a proxy for disengagement within the dataset window. The risk model still needs validation across future calendar windows. Offline ranking scores reflect which videos users had an opportunity to see and engage with. The dataset includes random video exposures, but users were never assigned to the proposed feed strategy, so its effect on retention remains unmeasured.

## Explore the Project

| Start here | What you'll find |
| --- | --- |
| [Analysis notebooks](notebooks/) | Walkthroughs from data auditing through experiment design |
| [Methodology](docs/methodology.md) and [metrics](docs/metrics.md) | Cohort definitions, evaluation details, and metric definitions |
| [Modeling decisions](docs/modeling_decisions.md) and [limitations](docs/limitations.md) | Modeling tradeoffs and threats to validity |

## Reproduce the Analysis

Download **KuaiRand-Pure** and follow the [data setup instructions](data/README.md). From the repository root, run the scripts in order.

```bash
python -m pip install -r requirements.txt
python src/data/phase1_data_understanding.py
python src/data/phase2_retention_analysis.py
python src/features/phase3_behavioral_features.py
python src/models/phase4_churn_modeling.py
python src/models/phase5_model_interpretation.py
python src/models/phase6_recommendation_system.py
python src/models/phase7_personalization_disengagement.py
python src/experiments/phase8_experiment_design.py
python src/causal/phase9_causal_assessment.py
```

Generated tables and figures are written under `reports/`. The feature table is written under `data/processed/`.
