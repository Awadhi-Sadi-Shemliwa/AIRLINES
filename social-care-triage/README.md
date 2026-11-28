# Who Do We Answer First? Triage for airline social-media customer care

**Result:** a simple, explainable text model lets the same care team reach **44%** of complaints in its fast-reply window instead of 30%,
which is close to the ceiling a perfect model could reach on these days.

![Capture curve](figures/03_capture_curve.png)

🎬 **Video:** [social-care-triage.mp4](video/social-care-triage.mp4) · 📊 **Power BI:** [`powerbi/`](powerbi/) · 📓 **Notebook:** [social_care_triage.ipynb](social_care_triage.ipynb)

## The business problem

US airlines received around 100,000 customer questions and complaints a month on Twitter (Twitter research, 2015). Speed matters commercially:
in a Twitter / Applied Marketing Science study, customers who got a reply were willing to pay about **$9 more** for a future ticket, and about **$20 more**
when the reply came within six minutes, while the median first reply took about 22 minutes. Most care teams work the queue first-come-first-served (FIFO).

## Hypotheses (α = 0.05)

* **H0-A:** The share of negative tweets is the same for every airline. *(Is there a problem worth solving?)*
* **H0-B:** A text model finds complaints no better than FIFO (ranking AUC = 0.5; 30% of complaints in the first 30% of the queue). *(Does the model add value?)*

## Data

14,640 tweets to six US airlines, 16–24 February 2015, labelled negative / neutral / positive with a reason for complaints
(Figure Eight / CrowdFlower *Data for Everyone*, CC BY-NC-SA 4.0). The raw file is not redistributed here: `get_data.py` downloads it.
@handles and links are removed so the model cannot learn which airline is mentioned.

## Results

**H0-A.** Complaint share runs from 36% (Virgin America) to 78% (US Airways); chi-square = 1164, p < 0.001, Cramér's V = 0.20. **Reject H0-A.**

![Complaint share by airline](figures/01_negative_share_by_airline.png)

**The model.** TF-IDF on words, word pairs and 3–5 letter fragments, feeding a class-balanced logistic regression. Trained on 16–21 Feb (7,151 tweets),
tested on 22–24 Feb (7,276 tweets), so it is judged the way it would be used.

| Metric (test days) | Value |
|---|---:|
| ROC AUC | **0.910** (permutation p < 0.001, 2,000 shuffles) |
| Complaints answered fast at 30% capacity | **43.7%** vs 30% FIFO (95% CI 43.0%–44.4%) |
| Ceiling for a perfect model | 44.8% (complaints are 67% of test mentions) |
| Routing to the right desk (operations / baggage / booking / service) | 75.8% accuracy vs 50.2% baseline, macro-F1 0.69 |

**Reject H0-B**: the model ranks complaints far better than FIFO.

![Top words](figures/02_top_words.png)

## From model impact to business impact

| Per 100,000 mentions a month | FIFO | Triage |
|---|---:|---:|
| Complaints (at the observed 63% rate) | 62,938 | 62,938 |
| Complaints answered in the fast window | 18,881 | **27,474** |
| Extra fast replies | | **+8,593** |
| Indicative willingness-to-pay uplift (≈ $11 each: $20 fast vs $9 slow) | | **≈ $95k a month** |

No extra headcount: the same team simply answers in a better order. The willingness-to-pay figure comes from a conjoint survey, so treat it as an indicator, not booked revenue.

## Limitations

* One week of 2015 data; channels and language have changed (X, WhatsApp, in-app chat), so the model must be retrained on current messages.
* Crowd-sourced labels are noisy; some tweets are ambiguous.
* Triage should reorder the queue, never drop neutral questions.

## References

* Twitter & Applied Marketing Science (2015). *Consumers spend after positive customer service interaction on Twitter.* Twitter Insights blog.
* Ma, L., Sun, B., & Kekre, S. (2015). The squeaky wheel gets the grease: An empirical analysis of customer voice and firm intervention on Twitter. *Marketing Science*, 34(5), 627–645.
* Gunarathne, P., Rui, H., & Seidmann, A. (2018). When social media delivers customer service: Differential customer treatment in the airline industry. *MIS Quarterly*, 42(2), 489–520.
* Pang, B., & Lee, L. (2008). Opinion mining and sentiment analysis. *Foundations and Trends in Information Retrieval*, 2(1–2), 1–135.

## Repository layout

| Path | What it is |
|---|---|
| `social_care_triage.ipynb` | The full analysis, executed, with every output |
| `social_care_triage.py` | The same notebook as a plain Python script (jupytext percent format) |
| `figures/` | Charts used in this README |
| `data/` | Processed data the notebook writes (test-day scores by tweet id; no tweet text or user names) |
| `powerbi/` | Power BI dashboard: data tables, screenshots and a build guide |
| `video/` | A 46-second explainer film of the result |
| `results.json` | Every number quoted in this README, written by the notebook |

## Reproduce

```bash
pip install -r requirements.txt
python get_data.py
jupyter nbconvert --to notebook --execute social_care_triage.ipynb --output social_care_triage.ipynb
```
