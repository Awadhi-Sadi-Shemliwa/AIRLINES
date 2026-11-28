# LinkedIn post

Airlines get thousands of complaints on social media every day. Who should an agent answer first? ✈️

Research by Twitter and Applied Marketing Science found customers were willing to pay about $20 more for a ticket when an airline replied within six minutes. Most care teams still work first-come, first-served.

So I built a triage model on 14,640 real tweets to six US airlines, trained on earlier days and tested on later ones.

🔬 H0: the model finds complaints no better than first-come-first-served.
H1: the model puts complaints first.

📈 Result: ROC AUC 0.91 on unseen days (permutation p < 0.001). If the team can answer 30% of mentions fast, triage reaches 44% of complaints instead of 30%, close to the 45% a perfect model could. I reject H0.

💼 From model to money: per 100,000 mentions a month, that is about 8,593 more complaints answered fast, with the same team and the same hours. A second model routes each complaint to the right desk (baggage, rebooking, service) 76% of the time.

🎬 Film, notebook and write-up:
https://github.com/Awadhi-Sadi-Shemliwa/AIRLINES/tree/main/social-care-triage

Part of my MSc Data Science portfolio at City St George's, University of London. I'd love to hear from anyone working in airline customer experience.

#Aviation #Airlines #CustomerExperience #NLP #MachineLearning #DataScience #Python #HypothesisTesting #MSc #London

---
Tagged pages: City St George's, University of London, British Airways, Virgin Atlantic, easyJet, American Airlines, United Airlines, Delta Air Lines, Southwest Airlines
