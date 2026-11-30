# Apollo Hospitals: Appointment No-Show and Patient Engagement Analysis

Exploratory data analysis in Python (pandas, seaborn, matplotlib) on 75,000 appointments (2022-2024) and 320 doctors.

## How to run
```bash
pip install pandas numpy matplotlib seaborn
python analysis.py
```
Place `apollo_appointments_fact.csv` and `apollo_doctors_dim.csv` in the same folder as `analysis.py`. Charts are saved to `charts/`.

## Method notes
- **No-show rate** = No-Show / (Completed + No-Show + Cancelled). Scheduled rows are excluded.
- **Quality metrics** (wait time, duration, satisfaction, utilisation) use Completed rows only.
- **Revenue** uses Completed rows only.
- **"None"** in chronic condition, membership, insurance provider and cancellation reason is treated as a real category, not missing data.
- **Overall no-show rate: 15.9%.**

---

## 1. Business Overview
![Volume trend](charts/01_volume_trend.png)
**Volume is flat:** 24,868 (2022), 25,054 (2023), 25,078 (2024). January is the strongest month (peak Jan 2024: 2,427) and August the weakest (low Aug 2023: 1,785).

![Outcome split](charts/02_outcome_split.png)
**Outcomes:** 73.7% Completed, 15.4% No-Show, 7.7% Cancelled, 3.1% Scheduled (all December 2024).

![Channel mix](charts/03_channel_mix.png)
**Channels:** Apollo App leads with 45.4% of bookings, then Website at 24.7%. Digital channels make up 70.1% of volume, and the mix is stable across years.

## 2. No-Show Analysis
![Specialty](charts/04_noshow_specialty.png) ![City](charts/05_noshow_city.png)
- **Specialty:** Psychiatry is highest (24.5%) and Neurology lowest (10.7%).
- **City:** Lucknow is highest (17.2%) and Pune lowest (13.3%). The city spread is narrow (about 4 points).

![Lead time](charts/06_noshow_lead_time.png)
- **Lead time:** The rate is lowest for 1-3 day bookings (14.3%) and 15.8% for same-day. It then rises steadily: 18.8% at 8-14 days, 19.5% at 15-21 days and 22.0% at 22-30 days. The overall linear correlation is weak (0.04) because most bookings are made within a week.

![Slots, weekend, lead](charts/07_noshow_slot_weekend_lead.png) ![Heatmap](charts/08_noshow_day_time_heatmap.png)
- **Evening vs morning:** 18.4% vs 13.7%.
- **Weekend vs weekday:** 18.7% vs 14.8%.
- **Long lead (15+ days) vs short lead:** 20.0% vs 15.8%.

![Type](charts/09_noshow_appt_type.png) ![Channel](charts/10_noshow_channel.png)
- **Appointment type:** Home Visit is riskiest (26.2%), then Video Consult (21.1%), then In-Clinic (12.2%).
- **Booking channel:** Walk-In is riskiest (20.9%) and Apollo App safest (14.2%).

## 3. Reminders and Engagement
![Reminders](charts/11_noshow_reminder.png)
**Reminders are the strongest lever found.**

| Reminder | No-show rate |
|---|---|
| No Reminder | 30.2% |
| SMS Only | 16.3% |
| SMS + WhatsApp | 13.5% |
| SMS + WhatsApp + Call | 11.4% |

The full bundle cuts no-shows by 18.8 points (62%) versus no reminder.

![Prior history](charts/12_noshow_prior_history.png)
**Prior no-shows predict future ones:** 15.2% with none, 20.3% with one, 26.7% with two and 30.6% with three. Only about 13% of appointments involve a patient with a prior no-show, so the overall linear correlation is weak (0.06).

![Member/repeat](charts/13_noshow_member_repeat.png)
- **Members vs non-members:** 12.7% vs 16.9%. Gold and Silver tiers are about the same (12.6% vs 12.7%).
- **Repeat vs first-time patients:** 8.6% vs 66.8%.
- *Caveat:* prior visits counts completed visits only, so a patient whose earlier bookings were no-shows still appears as first-time. The size of this gap is partly a definition effect.

## 4. Patient and Demographic Segmentation
![Demographics](charts/14_noshow_demographics.png)
- **Age group:** Adults 31-45 are highest (18.0%) and Children 0-12 lowest (13.5%).
- **Gender:** No real difference (Male 15.8%, Female 16.0%).
- **Chronic condition:** No real difference (16.0% with a condition vs 15.9% without).

![Visit reasons](charts/15_visit_reasons.png)
**Visit reasons:** Follow-up, Routine Checkup and Chronic Condition Management are the most common. Dropout varies little by reason, from 14.6% (Child Health) to 16.8% (Skin Issue).

![Age distribution](charts/16_age_distribution_specialties.png)
- **Paediatrics:** Median age 9, with patients up to 18.
- **Gynaecology and Psychiatry:** Both have median age 42 and are spread almost evenly from 1 to 85.
- **Data quality flag:** Gynaecology has 92 male patients and 480 patients under 13, which is unusual for real data.

## 5. Financial Performance
![Revenue lost](charts/17_revenue_lost.png)
**Revenue lost to no-shows:** 11,584 no-shows represent about INR 19.7M at listed fee, or about INR 15.7M using average realised revenue per specialty. This compares with INR 73.9M actually realised, so roughly 17.5% of potential revenue. This is an estimate that assumes each no-show would have completed. Dermatology, General Physician and Psychiatry lose the most.

![Avg revenue](charts/18_avg_revenue_specialty_type.png)
**Average revenue per completed visit:** Psychiatry is highest (INR 2,640) and General Physician lowest (INR 633). By type, Home Visit earns most (INR 1,960) and Video Consult least (INR 1,098).

![City and payments](charts/19_city_revenue_payment_mix.png)
**Cities and payments:** Bengaluru, Delhi and Mumbai generate 39% of revenue. Insurance is the top payment mode (21.1%), then Debit Card (13.3%).

![Insurance](charts/20_insurance_out_of_pocket.png)
**Insurance:** Insured patients pay INR 859 out of pocket on average vs INR 1,563 uninsured (45% lower). Insurers cover about INR 697 per insured visit. In this data, realised revenue for insured visits equals the patient's out-of-pocket amount.

## 6. Doctor Utilisation and Service Quality
![Utilisation](charts/21_doctor_utilisation.png)
**Utilisation** ranges only from 76.2% (Psychiatry) to 77.3% (Gastroenterology). It is nearly uniform across specialties.

![Wait times](charts/22_wait_times.png)
**Wait times** average 11.5 minutes. Differences by specialty (11.2 to 12.0) and time of day (11.5 to 11.6) are under a minute.

![Duration vs satisfaction](charts/23_duration_vs_satisfaction.png)
**Duration vs satisfaction:** There is no relationship (r = -0.00). Satisfaction averages 4.07/5, and wait time also has no relationship with it (r = 0.01).

![Experience vs fee](charts/24_experience_vs_fee.png)
**Experience vs fee:** Overall correlation is 0.28. Average fee rises from INR 1,320 (0-5 years) to INR 1,850 (20+ years). Within a specialty the correlation averages 0.93, so fee is driven mostly by specialty and experience together.

---

## Recommendations
1. **Never leave a booking without a reminder.** No-reminder patients no-show at 30.2% vs 11.4% with SMS + WhatsApp + Call.
2. **Target high-risk bookings** with the full reminder bundle: Home Visits, Video Consults, evening and weekend slots, 15+ day lead times, first-time patients and patients with prior no-shows.
3. **Use confirmation calls for Psychiatry** (24.5% no-show) and consider overbooking where no-show rates are persistently high.
4. **Grow Apollo Membership.** Members no-show less (12.7% vs 16.9%).
5. **Protect revenue in Dermatology, General Physician and Psychiatry,** which lose the most to no-shows.
6. **Utilisation, wait times and satisfaction are flat across specialties.** The levers for improvement are attendance and reminders, not scheduling or consultation length.

## Data notes
- Scheduled appointments (all December 2024) are excluded from no-show rates.
- Gynaecology and Psychiatry age distributions look synthetic (see Section 4).
