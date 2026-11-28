# %% [markdown]
# # Who Do We Answer First? Triage for airline social-media customer care
#
# **Business problem.** US airlines receive around **100,000** customer questions and complaints a month on Twitter/X
# (Twitter research, 2015). Social-care teams cannot answer them all at once, and speed is worth money: in a
# Twitter / Applied Marketing Science study, customers who got *any* reply from an airline were willing to pay about
# **$9 more** for a future ticket, and about **$20 more** when the reply came within six minutes. The median first reply
# took about 22 minutes.
#
# Most teams work the queue first-come-first-served (FIFO). If a model can push the angry customers to the top,
# the same team answers more complaints inside the fast window, at no extra headcount.
#
# **Hypotheses**
# * **H0-A (is there a problem worth solving?):** The share of negative tweets is the same for every airline.
# * **H0-B (does the model add value?):** A text model finds complaints no better than FIFO order (ranking AUC = 0.5;
#   share of complaints in the first 30% of the queue = 30%).
#
# α = 0.05 throughout. The model is trained on earlier days and tested on later days, so it is judged the way it would be used.

# %%
import re, json
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union
from sklearn.metrics import roc_auc_score, classification_report, f1_score, accuracy_score
import vizstyle as vs
vs.apply()
rng = np.random.default_rng(7)

# %% [markdown]
# ## 1. Data
# 14,640 tweets sent to six US airlines between 16 and 24 February 2015, each labelled by human annotators as
# negative, neutral or positive, with a reason for negative tweets (Figure Eight / CrowdFlower "Data for Everyone",
# CC BY-NC-SA 4.0; `get_data.py` downloads it).

# %%
df = pd.read_csv("data/Tweets.csv")
df["created"] = pd.to_datetime(df.tweet_created.str[:19])
df = df.drop_duplicates("tweet_id").drop_duplicates(["text", "airline"])
df["negative"] = (df.airline_sentiment == "negative").astype(int)
print(df.shape); print(df.airline_sentiment.value_counts(normalize=True).round(3))

# %% [markdown]
# ### Cleaning the text
# We remove @handles (so the model cannot "cheat" by learning which airline is mentioned), links, and lowercase everything.

# %%
def clean(t):
    t = re.sub(r"@\w+", " ", t)
    t = re.sub(r"http\S+", " ", t)
    t = t.replace("&amp;", "and")
    return re.sub(r"\s+", " ", t).strip().lower()
df["clean"] = df.text.map(clean)
df[["airline", "airline_sentiment", "clean"]].sample(5, random_state=1)

# %% [markdown]
# ## 2. Test H0-A: is negativity the same across airlines?

# %%
ct = pd.crosstab(df.airline, df.airline_sentiment)
chi2, p_chi, dof, _ = stats.chi2_contingency(ct)
cramers_v = np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))
neg_share = df.groupby("airline").negative.mean().sort_values()
print(ct); print(f"chi2={chi2:.1f}, dof={dof}, p={p_chi:.2e}, Cramer's V={cramers_v:.3f}")
print("DECISION H0-A:", "Reject - negativity differs by airline." if p_chi < 0.05 else "Fail to reject.")

# %%
fig, ax = plt.subplots(figsize=(8, 3.4))
ax.barh(neg_share.index, neg_share.values, color=vs.BLUE, height=0.6)
for i, v in enumerate(neg_share.values):
    ax.text(v + 0.01, i, f"{v:.0%}", va="center", fontsize=9)
ax.set_xlim(0, 1); ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}"); ax.grid(axis="x"); ax.grid(axis="y", visible=False)
ax.set_title("Share of mentions that are complaints, by airline (Feb 2015)")
plt.savefig("figures/01_negative_share_by_airline.png"); plt.show()

# %% [markdown]
# ## 3. The triage model
# **Time-based split:** train on 16–21 February, test on 22–24 February.
#
# **Model:** TF-IDF features (single words, word pairs and 3–5 letter fragments, which handle typos like "delayd")
# feeding a logistic regression. It is fast, explainable (we can list the words that push a tweet up the queue)
# and cheap to retrain daily, which is what a care team needs.

# %%
train = df[df.created < "2015-02-22"]; test = df[df.created >= "2015-02-22"]
print(len(train), "train tweets,", len(test), "test tweets")
features = make_union(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                      TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True))
model = make_pipeline(features, LogisticRegression(C=4, max_iter=2000, class_weight="balanced"))
model.fit(train.clean, train.negative)
test = test.assign(score=model.predict_proba(test.clean)[:, 1])
auc = roc_auc_score(test.negative, test.score)
print(f"Test ROC AUC = {auc:.3f}")
print(classification_report(test.negative, (test.score > 0.5).astype(int), target_names=["not negative", "negative"], digits=3))

# %% [markdown]
# ### What pushes a tweet up the queue?

# %%
vocab = np.concatenate([features.transformer_list[0][1].get_feature_names_out(), features.transformer_list[1][1].get_feature_names_out()])
w = model[-1].coef_[0]
word_mask = np.array([i < len(features.transformer_list[0][1].vocabulary_) for i in range(len(w))])
top = pd.Series(w[word_mask], index=vocab[word_mask]).sort_values()
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
top.tail(12).plot.barh(ax=axes[0], color=vs.ORANGE); axes[0].set_title("Words that signal a complaint")
top.head(12).plot.barh(ax=axes[1], color=vs.BLUE); axes[1].set_title("Words that signal 'no rush'")
for a in axes: a.grid(axis="x"); a.grid(axis="y", visible=False)
plt.tight_layout(); plt.savefig("figures/02_top_words.png"); plt.show()

# %% [markdown]
# ## 4. Test H0-B: does the model beat first-come-first-served?
# **Ranking test.** Under H0 the model's scores carry no information, so shuffling the labels should give AUCs as large
# as the real one. We shuffle 2,000 times.
#
# **Operational test.** Suppose the team can answer **30%** of incoming mentions inside the six-minute window.
# FIFO (in effect random with respect to sentiment) answers 30% of complaints fast. With triage, the team answers the top 30%
# by model score. We bootstrap the test days 2,000 times for a confidence interval.

# %%
y = test.negative.to_numpy(); s = test.score.to_numpy()
perm_auc = np.array([roc_auc_score(rng.permutation(y), s) for _ in range(2000)])
p_auc = (np.sum(perm_auc >= auc) + 1) / (len(perm_auc) + 1)

def capture(y, s, k=0.30):
    n = int(round(k * len(y))); idx = np.argsort(-s)[:n]
    return y[idx].sum() / y.sum()
cap = capture(y, s)
boot = []
for _ in range(2000):
    i = rng.integers(0, len(y), len(y)); boot.append(capture(y[i], s[i]))
ci = np.percentile(boot, [2.5, 97.5])
print(f"AUC={auc:.3f} vs shuffled max {perm_auc.max():.3f}; permutation p = {p_auc:.4f}")
print(f"Complaints answered fast: FIFO 30.0% vs triage {cap:.1%} (95% CI {ci[0]:.1%}-{ci[1]:.1%})")
print(f"Ceiling (perfect model): {min(0.30 / y.mean(), 1):.1%} - complaints are {y.mean():.0%} of test mentions")
reject_B = (p_auc < 0.05) and (ci[0] > 0.30)
print("DECISION H0-B:", "Reject - the model finds complaints far better than FIFO." if reject_B else "Fail to reject.")

# %%
ks = np.linspace(0.05, 1, 20)
caps = [capture(y, s, k) for k in ks]
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(ks, caps, color=vs.ORANGE, label="Triage by model score")
ax.plot(ks, ks, color=vs.GREY, ls="--", label="First come, first served")
ax.plot(ks, np.minimum(ks / y.mean(), 1), color=vs.AQUA, lw=1.5, ls=":", label="Perfect triage (ceiling)")
ax.axvline(0.30, color=vs.INK2, lw=0.8); ax.scatter([0.30], [cap], color=vs.ORANGE, s=60, zorder=3)
ax.annotate(f"{cap:.0%} of complaints\nanswered fast", (0.30, cap), (0.42, cap - 0.18), arrowprops=dict(arrowstyle="-", color=vs.INK2))
ax.set_xlabel("Share of mentions the team can answer fast"); ax.set_ylabel("Share of complaints answered fast")
for a in (ax.xaxis, ax.yaxis): a.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_title("Same team, same hours: triage reaches complaints first"); ax.legend(loc="lower right")
plt.savefig("figures/03_capture_curve.png"); plt.show()

# %% [markdown]
# ## 5. Routing: sending each complaint to the right desk
# A complaint about lost bags needs the baggage desk; a cancellation needs rebooking. We group the annotated reasons into
# four desks and train a second model on negative tweets (excluding "Can't Tell").

# %%
desk = {"Late Flight": "Operations", "Cancelled Flight": "Operations", "longlines": "Operations",
        "Lost Luggage": "Baggage", "Damaged Luggage": "Baggage", "Flight Booking Problems": "Booking",
        "Customer Service Issue": "Service", "Flight Attendant Complaints": "Service", "Bad Flight": "Service"}
neg = df[df.negativereason.isin(desk)].assign(desk=lambda d: d.negativereason.map(desk))
ntr, nte = neg[neg.created < "2015-02-22"], neg[neg.created >= "2015-02-22"]
router = make_pipeline(make_union(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                                  TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True)),
                       LogisticRegression(C=4, max_iter=2000, class_weight="balanced"))
router.fit(ntr.clean, ntr.desk); pred = router.predict(nte.clean)
majority = ntr.desk.value_counts().idxmax()
route_acc, route_f1 = accuracy_score(nte.desk, pred), f1_score(nte.desk, pred, average="macro")
base_acc = (nte.desk == majority).mean()
print(f"Routing accuracy {route_acc:.1%} vs {base_acc:.1%} sending all to '{majority}'; macro-F1 {route_f1:.3f}")
print(classification_report(nte.desk, pred, digits=3))

# %% [markdown]
# ## 6. From model to money
# Using the Twitter / AMS figures: a reply within six minutes was worth about $20 of extra willingness to pay, against about $9
# for a slower reply. So each complaint moved from "slow" to "fast" is worth roughly **$11** of willingness to pay.
# This is a stated-preference estimate, not booked revenue, so we treat it as an upper-bound indicator.

# %%
monthly_mentions = 100_000
neg_rate = df.negative.mean()
complaints = monthly_mentions * neg_rate
extra_fast = complaints * (cap - 0.30)
value = extra_fast * 11
impact = dict(monthly_mentions=monthly_mentions, complaints=complaints, fast_fifo=complaints * 0.30,
              fast_triage=complaints * cap, extra_fast_replies=extra_fast, wtp_uplift_usd=value)
pd.Series(impact).round(0)

# %% [markdown]
# ## 7. Limitations
# * **2015 data, one week.** Language and channels have moved on (X, WhatsApp, in-app chat); the model must be retrained on current messages.
# * **Labels are crowd-sourced** and some are low-confidence; noisy labels likely understate the true accuracy.
# * **Willingness to pay is not revenue.** The Twitter/AMS figures come from a conjoint survey, so the dollar value is indicative.
# * **Fairness of the queue.** Neutral questions still need answers; triage should reorder the queue, not drop anyone.
#
# ## References
# * Twitter & Applied Marketing Science (2015). *Consumers spend after positive customer service interaction on Twitter.* Twitter Insights blog.
# * Ma, L., Sun, B., & Kekre, S. (2015). The squeaky wheel gets the grease: An empirical analysis of customer voice and firm intervention on Twitter. *Marketing Science*, 34(5), 627–645.
# * Gunarathne, P., Rui, H., & Seidmann, A. (2018). When social media delivers customer service: Differential customer treatment in the airline industry. *MIS Quarterly*, 42(2), 489–520.
# * Pang, B., & Lee, L. (2008). Opinion mining and sentiment analysis. *Foundations and Trends in Information Retrieval*, 2(1–2), 1–135.

# %%
out = dict(chi2=float(chi2), p_chi=float(p_chi), cramers_v=float(cramers_v), neg_share={k: float(v) for k, v in neg_share.items()},
           auc=float(auc), p_auc=float(p_auc), capture30=float(cap), capture_ci=[float(c) for c in ci],
           route_acc=float(route_acc), route_base=float(base_acc), route_f1=float(route_f1),
           n_train=int(len(train)), n_test=int(len(test)), impact={k: float(v) for k, v in impact.items()}, reject_A=bool(p_chi < 0.05), reject_B=bool(reject_B))
json.dump(out, open("results.json", "w"), indent=2)
test[["tweet_id", "airline", "airline_sentiment", "negativereason", "created", "score"]].to_csv("data/test_tweets_scored.csv", index=False)
print(json.dumps(out, indent=1))
