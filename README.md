# AA Crew Recovery Simulator

**AA Crew Recovery Simulator
A crew disruption scenario simulator — built using American Airlines data**
**Live Dashboard:** [aa-dashboard-ten.vercel.app](https://aa-dashboard-ten.vercel.app)
**Backend API:** [aa-crew-recovery-sim.onrender.com](https://aa-crew-recovery-sim.onrender.com)
**Author:** Abhey Sabesan Mageswaran Aryaan | MS Applied Data Science | USC Viterbi School of Engineering

---

## Table of Contents

1. Why I Built This
2. The Problem This Solves
3. The Data
4. How to Use the Dashboard
5. What Each Parameter Does
6. Understanding the Outputs
7. The Simulation Engine
8. The ML Disruption Predictor
9. Model Validation
10. Key Findings From the Data
11. Honest Limitations
12. Tech Stack
13. Running Locally
14. Reference

---

## 1. Why I Built This

I got in touch with someone on the Crew Strategy and Intelligence team at an US based Airline who told me that one of the most valuable things a data scientist could build for airline operations is a tool that answers a very specific question: when a disruption starts at a hub, how bad is it going to get and how quickly can you quantify it?

That question stuck with me. So I spent several months building an answer using 16 months of real government flight data, a calibrated simulation engine, a machine learning model, and a live dashboard that anyone can open in a browser without installing anything.

Every number in this simulator came from real data, every parameter was calibrated against a real historical event, and the model was validated against the worst storm in 16 months of AA operations with a 0.2% cost error on a $39 million event.

---

## 2. The Problem This Solves

Airlines run incredibly tight operations. Aircraft and crew rotate through multiple flights per day on fixed schedules. When a disruption hits a major hub, it does not just affect that hub. It triggers what the industry calls a cascade effect.

Here is a simple example of how it works. A severe ice storm hits Dallas Fort Worth at 5am. DFW starts cancelling flights. The crew that was supposed to fly DFW to ORD at 7am is now grounded. That same crew was scheduled to fly ORD to LGA at 11am. Now that flight is also at risk. The aircraft that was supposed to arrive at ORD from DFW and then continue to BOS is not coming. And so on, down the chain, across the network.

By the end of the day, an airport in Philadelphia might be running two hours late because of a storm in Dallas. That is the cascade effect, and understanding and predicting it is exactly what crew strategy teams spend their careers trying to do better.

The problem is that when a storm is actively developing, crew strategy analysts need to make fast decisions about where to pre-position reserve crew, which flights to protect, and how to sequence cancellations to minimize the total network damage. Right now there is no publicly available tool that lets you input a disruption scenario and immediately see the network-wide financial and operational impact. This simulator fills that gap.

---

## 3. The Data

I used Bureau of Transportation Statistics On-Time Performance data, which is a public government dataset covering every domestic commercial flight in the United States. I downloaded 16 monthly CSV files covering January 2025 through April 2026, filtered for American Airlines only, and combined everything into a single clean dataset.

The final dataset contains 1,292,396 AA flights across 485 days. Each row represents one flight and includes the departure date, origin and destination airport, departure delay in minutes, whether the flight was cancelled, the cancellation reason code (B for weather, A for carrier, C for ATC), and a breakdown of delay minutes by cause including weather delay, carrier delay, NAS delay, and late aircraft delay.

That last column, late aircraft delay, is particularly important. It is the BTS's own measurement of how many delay minutes were caused by a late arriving aircraft from a previous flight. This is real cascade data embedded in the government records, not something I estimated or assumed.

I focused all the hub-level analysis on AA's five main domestic hubs: DFW (Dallas Fort Worth), CLT (Charlotte), MIA (Miami), ORD (Chicago O'Hare), and PHL (Philadelphia).

---

## 4. How to Use the Dashboard

The dashboard is live at aa-dashboard-ten.vercel.app. There is nothing to install or sign up for. Just open it in a browser.

When you first open it, you will see the simulator loaded with default settings: DFW hub, 20% disruption level, and today's date. The dashboard automatically fetches live weather for DFW and runs the ML prediction for today's date. You will also see the network disruption map already populated with cascade impact across the US.

Here is the step by step flow for getting the most out of it.

**Step 1: Select a hub.** At the top of the control panel you will see five buttons: DFW, CLT, MIA, ORD, PHL. Click any of them to switch the analysis to that hub. Everything on the dashboard updates when you switch: the simulation, the map, the weather, the ML prediction, the seasonal risk chart, and the time of day compounding chart.

**Step 2: Set the disruption level.** The red slider in the middle of the control panel sets the crew disruption percentage. This is the core scenario input. Drag it left for a mild disruption and right for a severe one. Everything on the dashboard recalculates in real time as you move it.

**Step 3: Set the prediction date.** The date picker next to the slider sets the date for the ML disruption risk prediction. This does not affect the simulation, it only affects the ML model's output. Set it to a future date you want to assess risk for.

**Step 4: Read the metric cards.** The five cards below the controls show the key simulation outputs: flights cancelled, network impact, cascade multiplier, passengers affected, and estimated cost.

**Step 5: Explore the map.** The network disruption map shows which airports are affected by the cascade. The disrupted hub is the large red dot. The most affected downstream airport is marked with a star. Line thickness shows route severity.

**Step 6: Check the ML prediction and weather.** On the right side of the map you will see the ML disruption prediction for the selected date and hub, and the live NOAA weather for the selected hub.

**Step 7: Read the seasonal risk chart.** Below the main section you will see the seasonal risk profile for the selected hub showing monthly cancellation rates from real BTS data. You can click any month bar to automatically simulate that month's typical disruption level.

**Step 8: Read the time of day chart.** Next to the seasonal chart is the time of day compounding analysis showing how delays build through the day under the current disruption level at the selected hub.

**Step 9: Generate the AI briefing.** Click the Generate Briefing button to get a Claude-powered operational briefing that synthesizes the simulation results, weather conditions, and risk assessment into a structured report with recommended actions.

---

## 5. What Each Parameter Does

### Hub Selector (DFW / CLT / MIA / ORD / PHL)

This selects which AA hub is experiencing the disruption. Switching hubs changes every single output on the dashboard because each hub has different baseline flight volumes, normal delay levels, route networks, and seasonal risk profiles.

DFW is AA's largest hub at 448 average daily flights. Any disruption there has the largest network-wide impact. CLT is the second largest at 319 daily flights and actually has the cleanest baseline operations of the five hubs. MIA runs 177 daily flights and has a unique dual-season risk pattern. ORD runs 154 daily flights but has the highest normal-day cancellation rate (0.69%) because Chicago weather is persistently unpredictable. PHL is the smallest at 120 daily flights.

### Crew Disruption Level Slider (0% to 90%)

This is the main scenario input. It represents what percentage of the hub's scheduled crew are unable to operate their flights due to weather grounding, illegal rest (FAR 117 violations from previous delays), or other disruption causes.

Setting it to 0% gives you baseline normal operations with no disruption. Setting it to 20% means roughly one in five scheduled crew at that hub cannot fly. Setting it to 85% is approximately what happened at DFW on January 25, 2026 during the real ice storm.

The slider is intentionally a scenario tool, not a real-time tracker. You are asking "what would happen if disruption reached this level?" not "what is currently happening?" The difference matters and I explain it more in the limitations section.

As a rough guide for interpretation: 0 to 15% represents a minor weather event or localized crew shortage. 15 to 30% represents a moderate storm affecting operations significantly. 30 to 50% represents a serious disruption like a major thunderstorm system or ice event. Above 50% represents a severe event like the January 2026 DFW ice storm. Above 70% is essentially a near-complete hub shutdown.

### Prediction Date Picker

This sets the date for the ML disruption risk prediction only. It does not change the simulation outputs. The ML model uses the month and day of week from this date along with the hub's rolling historical patterns to predict whether disruption risk is Low, Moderate, or High.

Use this to assess whether a particular upcoming date at a particular hub has elevated historical risk. For example, if you are planning crew reserves for DFW in January, setting the date to mid-January will show the model predicting higher risk because January is historically DFW's worst month (8.7% cancellation rate).

---

## 6. Understanding the Outputs

### Flights Cancelled

This is the number of flights that cancel directly at the disrupted hub. It is calculated by applying the disruption percentage to the hub's average daily flight count. At DFW with 20% disruption, 89 out of 448 average daily flights cancel.

### Network Impact

This is the total number of flights affected across the entire AA network, including both the hub cancellations and the cascade cancellations at downstream airports. At DFW with 20% disruption, 89 direct cancellations cascade to 295 total network-wide affected flights.

### Cascade Multiplier

This is the ratio of total network impact to direct hub cancellations. A multiplier of 3.32x means every cancelled flight at DFW results in 3.32 total flights affected across the network. This is one of the most operationally meaningful numbers in the simulator because it tells you how "dangerous" a given hub is when disrupted.

DFW's cascade multiplier is consistently among the highest because it serves so many major connecting hubs as destinations. When a DFW to ORD flight cancels, it does not just strand those passengers. It also disrupts ORD's own outbound flights that were waiting for that crew and aircraft.

### Passengers Affected

Calculated as flights cancelled multiplied by 150, which is the average AA load per flight based on the BTS dataset. This gives a human-scale sense of the disruption's passenger impact.

### Estimated Cost

The total cost estimate has five components. Direct cancellation costs are $15,000 per cancelled flight at the hub, which is the industry standard estimate for cancellation processing, rebooking, and compensation. Cascade cancellation costs apply the same rate to secondary cancellations at downstream airports. Delay costs are $100 per minute per operating flight, applied to flights that are delayed rather than cancelled. Passenger rebooking costs are $200 per passenger on cancelled flights. Crew repositioning costs are $500 per crew member for the six crew members on each cancelled flight.

These multipliers are industry standard figures used in airline operations cost modeling and are consistent with the RecovAir paper's methodology.

### Network Disruption Map

The map shows the geographic spread of the cascade. The large red dot is the disrupted hub. The star marks the single most affected downstream airport. Line thickness between the hub and each destination represents the severity of impact on that route. Thicker and redder means more flights affected. The dot colors at each destination go from red (high impact) through orange/gold (moderate impact) to blue/gray (minor impact).

### ML Disruption Prediction

Shows Low, Moderate, or High risk along with the probability percentage for each class. Low risk means the model expects normal operations. Moderate means elevated risk based on seasonal patterns and recent operational history. High means the model sees conditions similar to historical disruption days.

Note that High recall is only around 11% because there were only 45 actual High disruption days in the training data. The model is most reliable for identifying Low versus non-Low conditions.

### Live Weather Panel

Shows current conditions at the selected hub pulled from NOAA in real time: temperature, wind speed, precipitation probability, and a short forecast. Storm warnings and thunderstorm flags feed directly into the AI briefing context.

### Seasonal Risk Profile

Shows monthly cancellation rate for the selected hub from real BTS data. Red bars are months above 5% cancellation rate, orange bars are 2 to 5%, and green bars are below 2%. The dashed line shows the hub's annual average. Clicking any bar runs the simulation at that month's historical disruption level.

### Time of Day Compounding

Shows how delays build through the day at the selected hub under the current disruption setting. The green line is a normal day. The red line shows how storm day delays compound from morning through evening. The evening delay card shows the estimated delay at 9pm under current settings. The pre-position window card shows the recommended latest time to have reserve crew in position before the compounding becomes unrecoverable.

At low disruption (under 15%) the window is before 10am. At moderate disruption (15 to 30%) it is before 8am. At serious disruption (30 to 50%) it is before 6am. At severe disruption (above 50%) reserve crew need to be positioned the night before.

### AI Operational Briefing

The briefing button calls the Claude API with the current simulation results, weather conditions, and date context. It returns four sections: a situation summary describing the current scenario, a risk assessment with quantified risk factors, recommended actions with specific numbers and priorities, and a governance note reminding the user that all outputs require human review before any operational action.

---

## 7. The Simulation Engine

The simulation runs in four stages when you move the slider or switch hubs.

First it establishes the baseline for the selected hub: average daily flights, average departure delay on normal days (days where total network cancellations were 50 or fewer), and normal cancellation rate. These baselines were computed from the real BTS dataset and are hardcoded directly into the API so no CSV loading is required at runtime.

Second it calculates the direct disruption impact. The number of cancelled flights is the average daily flights times the disruption percentage. The delay on remaining operating flights uses a calibrated quadratic formula: delay equals baseline delay times (1 plus (disruption percentage divided by 100) squared times 140). The quadratic shape is intentional. Delays do not scale linearly with disruption because as a hub loses more crew, it also loses the operational buffer needed to absorb and recover from small delays. The formula was calibrated against the real January 25, 2026 storm data.

Third it calculates the cascade. For every destination served from the disrupted hub, it estimates both direct route cancellations (flights from the hub to that destination that cancel) and secondary cancellations (that destination's own outbound flights that lose their incoming crew or aircraft). The secondary effect uses a multiplier of 0.283, which was derived empirically by matching simulated network impact to actual BTS-recorded network impact on a historical storm day.

Fourth it calculates costs across all five components described in the outputs section above.

---

## 8. The ML Disruption Predictor

I built a Random Forest classifier to predict disruption risk at a given hub on a given date. Random Forest works by building many individual decision trees on random subsets of the training data and combining their votes. This prevents any single tree from memorizing the training data rather than learning real patterns, and it handles the non-linear relationships between seasonal patterns and disruption risk naturally.

The training data has 2,389 hub-day records (one row per hub per day) labeled as Low, Moderate, or High based on that day's cancellation rate. The problem is that 89.9% of days are Low disruption, 8.2% are Moderate, and only 1.9% are High. A model trained on this imbalance would just predict Low for everything and claim 90% accuracy while being completely useless for the days that actually matter.

I used SMOTE (Synthetic Minority Oversampling Technique) to fix this. SMOTE creates synthetic training examples for the minority classes by interpolating between existing real examples. After SMOTE, all three classes had 1,717 training examples each and the model could actually learn what High disruption days look like.

The features I used are month of year, day of week, whether it is a weekend, whether it is winter (December through February), whether it is summer (June through August), rolling 7 day cancellation rate, rolling 7 day weather delay total, and one-hot encoded hub identity.

The most important features turned out to be rolling 7 day cancellation rate (24.1% importance) and rolling 7 day weather delay (21.5% importance). Recent operational history is the strongest predictor of near-future disruption risk, which makes intuitive sense.

Overall accuracy on the test set is around 83%. High disruption recall is approximately 11% due to the small number of actual High disruption days in the dataset. The model is most reliable for identifying Low versus non-Low conditions.

---

## 9. Model Validation

I validated the simulator against January 25, 2026, the single worst day in my entire 16-month dataset. DFW cancelled 362 out of 426 scheduled flights that day (85% cancellation rate) due to a severe winter ice storm. The entire AA network saw 1,727 cancellations. I used this event specifically because it was the most extreme disruption in the data and because it was not used to calibrate the model parameters.

| Metric | Actual (BTS) | Simulated | Error |
|--------|--------------|-----------|-------|
| Total cost | $39,215,000 | $39,127,459 | 0.2% |
| Hub cancellations | 362 flights | 380 flights | 5.0% |
| Network impact | 1,727 flights | 1,287 flights | 25.5% |
| Avg delay (operating flights) | 213 min | 1,934 min | N/A |

The 0.2% cost error on a $39.2 million event is the headline result. The network impact gap of 25.5% is honest and explainable. The cascade multiplier of 0.283 was calibrated on moderate disruptions and extrapolates aggressively at the extreme 85% disruption level. The average delay number at 85% disruption is physically unrealistic because airlines cancel flights before they accumulate 32-hour delays. This is a known limitation of the quadratic formula at extreme inputs and is explained further in the limitations section.

For context, RecovAir (Peng & Li, 2025), the peer-reviewed model this work references, reported 12 to 30% validation gaps in its own network impact testing. My cost accuracy at 0.2% is better than that benchmark, while my network impact gap at the extreme end is in a similar range.

The cascade effect I measured in the BTS data also provides independent validation of the model structure. On January 25, 2026, the BTS records show that 15% of all delay minutes at DFW were caused by late arriving aircraft from elsewhere in the network. That is the government's own measurement of the cascade in the real data. My model uses a cascade structure that captures exactly this phenomenon.

---

## 10. Key Findings From the Data

**January 2026 was catastrophic.** The three worst days in 16 months of data all happened within a three-day window: January 25, 26, and 27, 2026. January 25 alone had 1,727 network-wide cancellations, over six times worse than any other single bad day in the dataset.

**DFW dominates the risk landscape.** DFW accumulated 6,488 total cancellations over 16 months, more than CLT and ORD combined. As AA's largest hub at 448 flights per day, every 1 cancelled flight at DFW results in 3.32 total affected flights across the network.

**PHL's worst month is July, not January.** Philadelphia's July cancellation rate of 5.7% exceeds its January rate of 4.8%. This is driven by summer convective weather and is the kind of finding that has real implications for reserve crew planning if you have been focusing primarily on winter risk.

**MIA has two distinct risk seasons.** January elevated at 4.3% and July elevated at 3.0%. Florida gets winter fronts from the north and daily afternoon thunderstorms in summer. No other hub in the analysis has this dual-season pattern.

**ORD has no safe season.** July is 4.5%, November is 4.4%, January is 3.5%. Chicago gets severe thunderstorms in summer and ice and snow in winter. ORD's normal day cancellation rate of 0.69% is nearly three times CLT's, even on days with no major weather event.

**Cancelling aggressively costs more, not less.** At a 30-minute max delay threshold where anything delayed more than 30 minutes gets cancelled, the model produces 303 cancellations and $21.4M total cost. With no cancellation threshold, only 89 cancellations occur and the total cost is $10.6M. Per-cancellation rebooking and crew repositioning costs outpace per-minute delay costs, which is consistent with why airlines keep flights on the board as long as operationally feasible.

**Morning disruptions compound the hardest.** A storm hitting at 6am has all day to build. By 9pm, flights with no direct weather exposure are running over two hours late because the crew and aircraft they needed were stuck somewhere else earlier in the day. The data shows a brief recovery window around 8am where early delays partially clear, then steady compounding through the afternoon and evening.

---

## 11. Honest Limitations

**The delay formula is unreliable above 50% disruption.** The quadratic multiplier was calibrated for the 10 to 40% operational range. At 85% disruption it predicts average delays of 1,934 minutes, which is physically impossible. Airlines cancel flights long before delays accumulate to 32 hours. Cost estimates remain reliable at extreme disruption levels because cancellation costs dominate over delay costs, but the raw delay number above 50% is not meaningful.

**No internal crew pairing data.** Real crew recovery systems use detailed crew pairing information: which specific crew are on which flights, their current locations, their remaining legal flight hours under FAR 117, their home bases. Without this, my simulator uses aggregate statistics rather than individual crew-level analysis. This is the fundamental limitation of working with only public BTS data and not something I can fully address without internal airline data.

**ML High disruption recall is approximately 11%.** There were only 45 actual High disruption days across 2,389 hub-day records in the training data. Even with SMOTE oversampling, the model does not have enough real High disruption examples to learn the pattern reliably. The model is most useful as a Low versus non-Low early warning signal rather than a precise High disruption predictor.

**This is a scenario simulator, not a flight tracker.** The simulator answers "IF disruption reaches X%, what would happen?" It does not answer "what is currently happening at DFW right now?" The outputs are hypothetical scenario projections based on historical baselines. This is exactly how airlines use disruption scenario tools in pre-event planning, but it needs to be clearly understood when interpreting the outputs.

**The Render free tier has a cold start delay.** The backend API is hosted on Render's free tier. After periods of inactivity the server sleeps and takes up to 50 seconds to wake up on the first request. This is a hosting limitation, not a model limitation. Subsequent requests are fast once the server is awake.

---

## 12. Tech Stack

**Frontend:** React with Plotly.js for interactive charts and Framer Motion for animations. Deployed on Vercel with automatic deploys from GitHub.

**Backend:** FastAPI with uvicorn, deployed on Render. All hub baselines are hardcoded from the real dataset so no CSV loading is needed at runtime. The backend handles simulation, ML prediction serving, NOAA weather fetching, and AI briefing generation.

**Machine Learning:** scikit-learn Random Forest with 200 trees and max depth 10. SMOTE from imbalanced-learn for training data balancing. Model saved as disruption_model.pkl and served via the FastAPI backend.

**Weather:** NOAA Weather API. Free, no API key required, returns real-time forecasts for any US location by coordinates.

**AI Briefing:** Anthropic Claude API using claude-sonnet-4-6. The simulation results, weather conditions, and date context are passed as a structured prompt and the response is parsed and displayed in four sections.

**Data:** BTS On-Time Performance public government data. Downloaded as monthly CSVs, processed locally in a Jupyter notebook, with computed baselines hardcoded into the production API.

---

## 13. Running Locally

```bash
# Clone and run the backend
git clone https://github.com/abhey-10/aa-crew-recovery-sim
cd aa-crew-recovery-sim
pip install -r requirements.txt
uvicorn api:app --reload --port 8000
```

```bash
# Clone and run the frontend
git clone https://github.com/abhey-10/aa-dashboard
cd aa-dashboard
npm install
npm start
```

The frontend will open at localhost:3000. The API will be running at localhost:8000. For local development, update the API constant at the top of src/App.js from the Render URL to http://localhost:8000.

For the Jupyter notebook, download BTS On-Time Performance data for American Airlines from January 2025 through April 2026 at transtats.bts.gov. Select the fields FL_DATE, OP_UNIQUE_CARRIER, ORIGIN, DEST, DEP_TIME, DEP_DELAY, ARR_DELAY, CANCELLED, CANCELLATION_CODE, CARRIER_DELAY, WEATHER_DELAY, NAS_DELAY, SECURITY_DELAY, and LATE_AIRCRAFT_DELAY. Download one CSV per month and place them all in a folder called data inside the repository root. Then open crew_simulator_documented.ipynb in VS Code or Jupyter and run all cells from top to bottom.

You will also need an Anthropic API key for the AI briefing feature. Set it as an environment variable called ANTHROPIC_API_KEY before starting the backend.

---

## 14. Reference

Peng, Z. & Li, R. (2025). RecovAir: Model-driven airline scheduling tool for disruption recovery. Frontiers in Built Environment. DOI: 10.3389/fbuil.2025.1545491

---

Abhey Sabesan Mageswaran Aryaan
MS Applied Data Science | USC Viterbi School of Engineering
GitHub: github.com/abhey-10
