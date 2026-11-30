"""
Apollo Hospitals - Appointment No-Show and Patient Engagement Analysis
-----------------------------------------------------------------------
Run:  python analysis.py
Keep apollo_appointments_fact.csv and apollo_doctors_dim.csv in the same folder.
Charts are saved to ./charts and key insights are printed after every analysis.

Rules used throughout (from the project brief):
  * No-show rate = No-Show / (Completed + No-Show + Cancelled); Scheduled excluded.
  * Quality metrics (wait, duration, satisfaction, utilisation) -> Completed rows only.
  * Revenue analysis -> Completed rows only.
  * The text value "None" is a real category (not applicable), not a missing value.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", palette="deep")
os.makedirs("charts", exist_ok=True)


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def save(name):
    plt.tight_layout()
    plt.savefig(f"charts/{name}.png", dpi=130, bbox_inches="tight")
    plt.show()


def header(text):
    print("\n" + "=" * 78 + f"\n{text}\n" + "=" * 78)


def insight(text):
    print(f"\n>> INSIGHT: {text}")


def ns_rate(data, by):
    """No-show rate (%) by a column, using only Completed/No-Show/Cancelled rows."""
    v = data[data["appointment_status"].isin(["Completed", "No-Show", "Cancelled"])]
    out = (v.groupby(by, observed=True)["appointment_status"]
             .apply(lambda s: (s == "No-Show").mean() * 100)
             .rename("no_show_rate_pct").reset_index())
    return out


def rate_bar(data, by, title, fname, order=None, horizontal=False, figsize=(9, 5)):
    r = ns_rate(data, by)
    if order is None:
        r = r.sort_values("no_show_rate_pct", ascending=False)
    else:
        r = r.set_index(by).loc[order].reset_index()
    plt.figure(figsize=figsize)
    if horizontal:
        ax = sns.barplot(data=r, y=by, x="no_show_rate_pct", hue=by, legend=False)
        for c in ax.containers:
            ax.bar_label(c, fmt="%.1f%%", padding=2, fontsize=8)
        ax.set_xlabel("No-show rate (%)"); ax.set_ylabel("")
    else:
        ax = sns.barplot(data=r, x=by, y="no_show_rate_pct", hue=by, legend=False)
        for c in ax.containers:
            ax.bar_label(c, fmt="%.1f%%", padding=2, fontsize=8)
        ax.set_ylabel("No-show rate (%)"); ax.set_xlabel("")
        plt.xticks(rotation=30, ha="right")
    ax.axvline(OVERALL_NS, color="red", ls="--", lw=1) if horizontal else ax.axhline(OVERALL_NS, color="red", ls="--", lw=1)
    ax.set_title(f"{title}\n(red line = overall {OVERALL_NS:.1f}%)")
    save(fname)
    return r


# ----------------------------------------------------------------------------
# Load data
# ----------------------------------------------------------------------------
# keep_default_na=False so the text "None" stays a category; only truly empty cells become NaN
df = pd.read_csv("apollo_appointments_fact.csv", keep_default_na=False, na_values=[""])
doc = pd.read_csv("apollo_doctors_dim.csv", keep_default_na=False, na_values=[""])

df["appointment_date"] = pd.to_datetime(df["appointment_date"])
df["booking_date"] = pd.to_datetime(df["booking_date"])

# Join doctor-level attributes (only the columns not already in the fact table)
df = df.merge(doc[["doctor_id", "experience_years", "rating", "avg_slot_duration_min"]],
              on="doctor_id", how="left")

valid = df[df["appointment_status"].isin(["Completed", "No-Show", "Cancelled"])]
completed = df[df["appointment_status"] == "Completed"]
OVERALL_NS = (valid["appointment_status"] == "No-Show").mean() * 100

header("DATA OVERVIEW")
print("Fact shape:", df.shape, "| Doctors shape:", doc.shape)
print("Date range:", df["appointment_date"].min().date(), "to", df["appointment_date"].max().date())
print("Rows with NaN after load (non-Completed quality columns are expected to be null):")
print(df.isna().sum()[df.isna().sum() > 0])


# ============================================================================
# 1. BUSINESS OVERVIEW
# ============================================================================
header("1. BUSINESS OVERVIEW")

# --- Q1: volume trend -------------------------------------------------------
df["month"] = df["appointment_date"].dt.to_period("M").dt.to_timestamp()
df["year_quarter"] = df["appointment_date"].dt.to_period("Q").astype(str)
monthly = df.groupby("month").size().reset_index(name="appointments")
quarterly = df.groupby("year_quarter").size().reset_index(name="appointments")
yearly = df.groupby("appointment_year").size()

fig, axes = plt.subplots(1, 2, figsize=(16, 5))
sns.lineplot(data=monthly, x="month", y="appointments", marker="o", ax=axes[0])
axes[0].set_title("Monthly Appointment Volume (2022-2024)")
axes[0].set_xlabel(""); axes[0].set_ylabel("Appointments")
axes[0].tick_params(axis="x", rotation=45)
sns.barplot(data=quarterly, x="year_quarter", y="appointments", ax=axes[1], color="steelblue")
axes[1].set_title("Quarterly Appointment Volume")
axes[1].set_xlabel(""); axes[1].set_ylabel("Appointments")
axes[1].tick_params(axis="x", rotation=45)
for c in axes[1].containers:
    axes[1].bar_label(c, fmt="%d", fontsize=8)
save("01_volume_trend")

peak, low = monthly.loc[monthly["appointments"].idxmax()], monthly.loc[monthly["appointments"].idxmin()]
growth = (yearly.loc[2024] / yearly.loc[2022] - 1) * 100
seasonal = df.groupby("appointment_month").size()
month_name = lambda m: pd.Timestamp(2000, int(m), 1).strftime("%B")
insight(f"Yearly volume: {yearly.to_dict()} - 2024 is {growth:+.1f}% vs 2022, so volume is essentially flat (no growth trend). "
        f"Peak month {peak['month']:%b %Y} ({peak['appointments']:,}); lowest {low['month']:%b %Y} ({low['appointments']:,}). "
        f"Strongest calendar month overall: {month_name(seasonal.idxmax())}; weakest: {month_name(seasonal.idxmin())}. "
        f"(Note: Scheduled rows are all in Dec 2024, so that month is slightly understated for completed visits.)")

# --- Q2: outcome split ------------------------------------------------------
status = df["appointment_status"].value_counts().rename_axis("status").reset_index(name="count")
status["pct"] = status["count"] / status["count"].sum() * 100
plt.figure(figsize=(8, 5))
ax = sns.barplot(data=status, x="status", y="count", hue="status", legend=False)
for i, r in status.iterrows():
    ax.text(i, r["count"], f"{r['pct']:.1f}%", ha="center", va="bottom", fontweight="bold")
ax.set_title("Appointment Outcome Split"); ax.set_xlabel(""); ax.set_ylabel("Appointments")
save("02_outcome_split")
print(status.to_string(index=False))
insight(f"Of all bookings, {status.set_index('status').loc['Completed','pct']:.1f}% were completed, "
        f"{status.set_index('status').loc['No-Show','pct']:.1f}% were no-shows and "
        f"{status.set_index('status').loc['Cancelled','pct']:.1f}% were cancelled. "
        f"Using the brief's definition (Scheduled excluded) the overall no-show rate is {OVERALL_NS:.1f}%.")

# --- Q3: channels -----------------------------------------------------------
channel = df["booking_channel"].value_counts().rename_axis("channel").reset_index(name="count")
channel["pct"] = channel["count"] / channel["count"].sum() * 100
mix = df.groupby(["appointment_year", "booking_channel"]).size().unstack(fill_value=0)
mix_pct = mix.div(mix.sum(axis=1), axis=0) * 100

fig, axes = plt.subplots(1, 2, figsize=(16, 5))
sns.barplot(data=channel, x="count", y="channel", hue="channel", legend=False, ax=axes[0])
for i, r in channel.iterrows():
    axes[0].text(r["count"], i, f"  {r['pct']:.1f}%", va="center")
axes[0].set_title("Appointments by Booking Channel"); axes[0].set_xlabel("Appointments"); axes[0].set_ylabel("")
sns.heatmap(mix_pct, annot=True, fmt=".1f", cmap="Blues", ax=axes[1], cbar_kws={"label": "% of year"})
axes[1].set_title("Channel Mix by Year (%)"); axes[1].set_xlabel(""); axes[1].set_ylabel("")
save("03_channel_mix")
insight(f"{channel.iloc[0]['channel']} is the biggest channel ({channel.iloc[0]['pct']:.1f}% of bookings), followed by "
        f"{channel.iloc[1]['channel']} ({channel.iloc[1]['pct']:.1f}%). The two digital channels (App + Website) "
        f"together drive {channel[channel['channel'].isin(['Apollo App','Website'])]['pct'].sum():.1f}% of volume. "
        f"Channel mix is {'stable' if (mix_pct.max() - mix_pct.min()).max() < 3 else 'shifting'} across years.")


# ============================================================================
# 2. NO-SHOW ANALYSIS
# ============================================================================
header("2. NO-SHOW ANALYSIS")

# --- Q1: specialty and city -------------------------------------------------
spec = rate_bar(df, "specialty", "No-Show Rate by Specialty", "04_noshow_specialty", horizontal=True, figsize=(9, 6))
city = rate_bar(df, "city", "No-Show Rate by City", "05_noshow_city", horizontal=True, figsize=(9, 6))
insight(f"Highest no-show specialty: {spec.iloc[0]['specialty']} ({spec.iloc[0]['no_show_rate_pct']:.1f}%); "
        f"lowest: {spec.iloc[-1]['specialty']} ({spec.iloc[-1]['no_show_rate_pct']:.1f}%). "
        f"Highest city: {city.iloc[0]['city']} ({city.iloc[0]['no_show_rate_pct']:.1f}%); "
        f"lowest: {city.iloc[-1]['city']} ({city.iloc[-1]['no_show_rate_pct']:.1f}%).")

# --- Q2: lead time ----------------------------------------------------------
df["lead_bucket"] = pd.cut(df["booking_lead_days"], bins=[-1, 0, 3, 7, 14, 21, 30],
                           labels=["Same day", "1-3 days", "4-7 days", "8-14 days", "15-21 days", "22-30 days"])
valid = df[df["appointment_status"].isin(["Completed", "No-Show", "Cancelled"])]
lead_order = ["Same day", "1-3 days", "4-7 days", "8-14 days", "15-21 days", "22-30 days"]
lead = rate_bar(df, "lead_bucket", "No-Show Rate by Booking Lead Time", "06_noshow_lead_time", order=lead_order)
corr_lead = valid.assign(ns=(valid["appointment_status"] == "No-Show").astype(int))[["booking_lead_days", "ns"]].corr().iloc[0, 1]
best_lead = lead.loc[lead["no_show_rate_pct"].idxmin()]
insight(f"Lead time matters but not in a straight line: no-shows are lowest for {best_lead['lead_bucket']} bookings "
        f"({best_lead['no_show_rate_pct']:.1f}%), same-day is {lead.iloc[0]['no_show_rate_pct']:.1f}%, and the rate then rises steadily to "
        f"{lead.iloc[-1]['no_show_rate_pct']:.1f}% for 22-30 day bookings. Overall linear correlation is weak ({corr_lead:.2f}) "
        f"because most bookings are made within a week.")

# --- Q3: evening, weekends, long lead --------------------------------------
df["day_type"] = np.where(df["appointment_day_of_week"] >= 5, "Weekend", "Weekday")
df["long_lead"] = np.where(df["booking_lead_days"] >= 15, "Long lead (15+ days)", "Short lead (<15 days)")
valid = df[df["appointment_status"].isin(["Completed", "No-Show", "Cancelled"])]

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, col, order in zip(axes, ["time_of_day", "day_type", "long_lead"],
                          [["Morning", "Afternoon", "Evening"], ["Weekday", "Weekend"],
                           ["Short lead (<15 days)", "Long lead (15+ days)"]]):
    r = ns_rate(df, col).set_index(col).loc[order].reset_index()
    sns.barplot(data=r, x=col, y="no_show_rate_pct", hue=col, legend=False, ax=ax)
    for c in ax.containers:
        ax.bar_label(c, fmt="%.1f%%", padding=2)
    ax.axhline(OVERALL_NS, color="red", ls="--", lw=1)
    ax.set_xlabel(""); ax.set_ylabel("No-show rate (%)"); ax.set_title(col.replace("_", " ").title())
    ax.tick_params(axis="x", rotation=15)
fig.suptitle("No-Show Rate: Time of Day, Weekend vs Weekday, Lead Time", y=1.02)
save("07_noshow_slot_weekend_lead")

dow = ns_rate(df, "appointment_day").set_index("appointment_day").loc[
    ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]].reset_index()
tod = ns_rate(df, "time_of_day").set_index("time_of_day")["no_show_rate_pct"]
dt = ns_rate(df, "day_type").set_index("day_type")["no_show_rate_pct"]
ll = ns_rate(df, "long_lead").set_index("long_lead")["no_show_rate_pct"]
hm = (valid.assign(ns=(valid["appointment_status"] == "No-Show") * 100)
           .pivot_table(index="appointment_day", columns="time_of_day", values="ns", aggfunc="mean")
           .reindex(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])[["Morning", "Afternoon", "Evening"]])
plt.figure(figsize=(7, 5))
sns.heatmap(hm, annot=True, fmt=".1f", cmap="Reds")
plt.title("No-Show Rate (%) - Weekday x Time of Day"); plt.xlabel(""); plt.ylabel("")
save("08_noshow_day_time_heatmap")
insight(f"Evening slots: {tod['Evening']:.1f}% vs Morning {tod['Morning']:.1f}%. "
        f"Weekend: {dt['Weekend']:.1f}% vs Weekday {dt['Weekday']:.1f}%. "
        f"Long-lead (15+ days): {ll['Long lead (15+ days)']:.1f}% vs short-lead {ll['Short lead (<15 days)']:.1f}%.")

# --- Q4: appointment type and channel --------------------------------------
atype = rate_bar(df, "appointment_type", "No-Show Rate by Appointment Type", "09_noshow_appt_type", figsize=(7, 5))
chan = rate_bar(df, "booking_channel", "No-Show Rate by Booking Channel", "10_noshow_channel", figsize=(8, 5))
insight(f"Riskiest appointment type: {atype.iloc[0]['appointment_type']} ({atype.iloc[0]['no_show_rate_pct']:.1f}%), "
        f"safest: {atype.iloc[-1]['appointment_type']} ({atype.iloc[-1]['no_show_rate_pct']:.1f}%). "
        f"Riskiest channel: {chan.iloc[0]['booking_channel']} ({chan.iloc[0]['no_show_rate_pct']:.1f}%), "
        f"safest: {chan.iloc[-1]['booking_channel']} ({chan.iloc[-1]['no_show_rate_pct']:.1f}%).")


# ============================================================================
# 3. REMINDER AND ENGAGEMENT EFFECTIVENESS
# ============================================================================
header("3. REMINDER AND ENGAGEMENT EFFECTIVENESS")

# --- Q1: reminders ----------------------------------------------------------
rem_order = ["No Reminder", "SMS Only", "SMS + WhatsApp", "SMS + WhatsApp + Call"]
rem = rate_bar(df, "reminder_type", "No-Show Rate by Reminder Type", "11_noshow_reminder", order=rem_order, figsize=(9, 5))
r = rem.set_index("reminder_type")["no_show_rate_pct"]
print(rem.assign(reduction_vs_no_reminder_pts=lambda x: r["No Reminder"] - x["no_show_rate_pct"]).to_string(index=False))
insight(f"Patients with no reminder no-show {r['No Reminder']:.1f}% of the time. SMS only cuts it to {r['SMS Only']:.1f}%, "
        f"SMS+WhatsApp to {r['SMS + WhatsApp']:.1f}%, and the full bundle with a call to {r['SMS + WhatsApp + Call']:.1f}% "
        f"- a {r['No Reminder'] - r['SMS + WhatsApp + Call']:.1f} point "
        f"({(1 - r['SMS + WhatsApp + Call'] / r['No Reminder']) * 100:.0f}%) reduction.")

# --- Q2: prior no-show history ---------------------------------------------
df["prior_ns_bucket"] = pd.cut(df["patient_prior_no_shows"], bins=[-1, 0, 1, 2, 100], labels=["0", "1", "2", "3+"])
pns = rate_bar(df, "prior_ns_bucket", "No-Show Rate by Prior No-Shows", "12_noshow_prior_history",
               order=["0", "1", "2", "3+"], figsize=(7, 5))
plt.close("all")
valid = df[df["appointment_status"].isin(["Completed", "No-Show", "Cancelled"])]
c2 = valid.assign(ns=(valid["appointment_status"] == "No-Show").astype(int))[["patient_prior_no_shows", "ns"]].corr().iloc[0, 1]
insight(f"Prior no-shows predict future ones: {pns.iloc[0]['no_show_rate_pct']:.1f}% for patients with none, rising step by step to "
        f"{pns.iloc[-1]['no_show_rate_pct']:.1f}% for 3+ (about double). Only ~{(df['patient_prior_no_shows'] > 0).mean() * 100:.0f}% of "
        f"appointments involve a patient with a prior no-show, so the weak overall correlation ({c2:.2f}) reflects a small high-risk group. "
        f"Flag repeat no-showers for extra reminders or deposits.")

# --- Q3: members and repeat patients ---------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, col, order in zip(axes, ["apollo_member", "repeat_visit", "membership_type"],
                          [["Yes", "No"], ["Yes", "No"], ["Apollo Gold", "Apollo Silver", "None"]]):
    rr = ns_rate(df, col).set_index(col).loc[order].reset_index()
    sns.barplot(data=rr, x=col, y="no_show_rate_pct", hue=col, legend=False, ax=ax)
    for c in ax.containers:
        ax.bar_label(c, fmt="%.1f%%", padding=2)
    ax.axhline(OVERALL_NS, color="red", ls="--", lw=1)
    ax.set_xlabel(""); ax.set_ylabel("No-show rate (%)")
axes[0].set_title("Apollo member?"); axes[1].set_title("Repeat patient?"); axes[2].set_title("Membership tier")
save("13_noshow_member_repeat")
mem = ns_rate(df, "apollo_member").set_index("apollo_member")["no_show_rate_pct"]
rep = ns_rate(df, "repeat_visit").set_index("repeat_visit")["no_show_rate_pct"]
mt = ns_rate(df, "membership_type").set_index("membership_type")["no_show_rate_pct"]
insight(f"Members no-show {mem['Yes']:.1f}% vs non-members {mem['No']:.1f}%. Repeat patients {rep['Yes']:.1f}% vs "
        f"first-time {rep['No']:.1f}% - first-time patients are by far the riskiest segment. "
        f"(Caveat: prior_visits counts completed visits, so a patient whose earlier bookings were no-shows still looks 'first-time'.) By tier: Gold {mt['Apollo Gold']:.1f}%, Silver {mt['Apollo Silver']:.1f}%.")


# ============================================================================
# 4. PATIENT AND DEMOGRAPHIC SEGMENTATION
# ============================================================================
header("4. PATIENT AND DEMOGRAPHIC SEGMENTATION")

# --- Q1: age, gender, chronic ----------------------------------------------
age_order = ["Child (0-12)", "Teen (13-18)", "Young Adult (19-30)", "Adult (31-45)", "Middle-aged (46-60)", "Senior (60+)"]
fig, axes = plt.subplots(1, 3, figsize=(17, 5))
for ax, col, order in zip(axes, ["age_group", "patient_gender", "patient_chronic_condition"],
                          [age_order, ["Male", "Female"], None]):
    rr = ns_rate(df, col)
    rr = rr.set_index(col).loc[order].reset_index() if order else rr.sort_values("no_show_rate_pct", ascending=False)
    sns.barplot(data=rr, x=col, y="no_show_rate_pct", hue=col, legend=False, ax=ax)
    for c in ax.containers:
        ax.bar_label(c, fmt="%.1f%%", padding=2, fontsize=8)
    ax.axhline(OVERALL_NS, color="red", ls="--", lw=1)
    ax.set_xlabel(""); ax.set_ylabel("No-show rate (%)"); ax.tick_params(axis="x", rotation=30)
axes[0].set_title("Age group"); axes[1].set_title("Gender"); axes[2].set_title("Chronic condition")
save("14_noshow_demographics")
ag = ns_rate(df, "age_group").sort_values("no_show_rate_pct", ascending=False)
gd = ns_rate(df, "patient_gender").set_index("patient_gender")["no_show_rate_pct"]
cc = ns_rate(df, "patient_chronic_condition").sort_values("no_show_rate_pct", ascending=False)
chronic_yes = valid[valid["patient_chronic_condition"] != "None"]
chronic_no = valid[valid["patient_chronic_condition"] == "None"]
insight(f"Highest-risk age group: {ag.iloc[0]['age_group']} ({ag.iloc[0]['no_show_rate_pct']:.1f}%); lowest: "
        f"{ag.iloc[-1]['age_group']} ({ag.iloc[-1]['no_show_rate_pct']:.1f}%). "
        f"Gender gap is {abs(gd['Male'] - gd['Female']):.1f} pts (Male {gd['Male']:.1f}%, Female {gd['Female']:.1f}%). "
        f"Patients with a chronic condition no-show {(chronic_yes['appointment_status'] == 'No-Show').mean() * 100:.1f}% "
        f"vs {(chronic_no['appointment_status'] == 'No-Show').mean() * 100:.1f}% without; "
        f"highest condition: {cc.iloc[0]['patient_chronic_condition']} ({cc.iloc[0]['no_show_rate_pct']:.1f}%).")

# --- Q2: visit reasons ------------------------------------------------------
reason_cnt = df["visit_reason"].value_counts().rename_axis("visit_reason").reset_index(name="count")
reason_ns = ns_rate(df, "visit_reason")
reason = reason_cnt.merge(reason_ns, on="visit_reason")
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
sns.barplot(data=reason.sort_values("count", ascending=False), y="visit_reason", x="count",
            hue="visit_reason", legend=False, ax=axes[0])
axes[0].set_title("Visit Reasons by Volume"); axes[0].set_xlabel("Appointments"); axes[0].set_ylabel("")
sns.barplot(data=reason.sort_values("no_show_rate_pct", ascending=False), y="visit_reason", x="no_show_rate_pct",
            hue="visit_reason", legend=False, ax=axes[1])
axes[1].axvline(OVERALL_NS, color="red", ls="--", lw=1)
axes[1].set_title("No-Show Rate by Visit Reason"); axes[1].set_xlabel("No-show rate (%)"); axes[1].set_ylabel("")
save("15_visit_reasons")
rs = reason.sort_values("no_show_rate_pct", ascending=False)
insight(f"Most common reasons: {', '.join(reason_cnt['visit_reason'].head(3))}. "
        f"Highest dropout: {rs.iloc[0]['visit_reason']} ({rs.iloc[0]['no_show_rate_pct']:.1f}%) and "
        f"{rs.iloc[1]['visit_reason']} ({rs.iloc[1]['no_show_rate_pct']:.1f}%); "
        f"lowest: {rs.iloc[-1]['visit_reason']} ({rs.iloc[-1]['no_show_rate_pct']:.1f}%).")

# --- Q3: age distribution within specialties -------------------------------
focus = ["Paediatrics", "Gynaecology", "Psychiatry"]
sub = df[df["specialty"].isin(focus)]
fig, axes = plt.subplots(1, 4, figsize=(20, 5))
for ax, s in zip(axes[:3], focus):
    sns.histplot(sub[sub["specialty"] == s]["patient_age"], bins=20, kde=True, ax=ax)
    ax.set_title(f"{s} - patient age"); ax.set_xlabel("Age"); ax.set_ylabel("Patients")
sns.boxplot(data=sub, x="specialty", y="patient_age", order=focus, hue="specialty", legend=False, ax=axes[3])
axes[3].set_title("Age spread by specialty")
save("16_age_distribution_specialties")
desc = sub.groupby("specialty")["patient_age"].describe()[["mean", "50%", "min", "max"]]
print(desc.round(1))
insight(f"Paediatrics skews young (median age {desc.loc['Paediatrics','50%']:.0f}, max {desc.loc['Paediatrics','max']:.0f}); "
        f"Gynaecology median {desc.loc['Gynaecology','50%']:.0f} (range {desc.loc['Gynaecology','min']:.0f}-{desc.loc['Gynaecology','max']:.0f}); "
        f"Psychiatry median {desc.loc['Psychiatry','50%']:.0f} (range {desc.loc['Psychiatry','min']:.0f}-{desc.loc['Psychiatry','max']:.0f}). "
        f"Data note: Gynaecology has {(sub[(sub['specialty']=='Gynaecology') & (sub['patient_gender']=='Male')].shape[0])} male patients and "
        f"{(sub[(sub['specialty']=='Gynaecology') & (sub['patient_age']<13)].shape[0])} patients under 13, and Gynaecology/Psychiatry ages "
        f"are spread almost evenly from 1 to 85 - unusual for real data.")


# ============================================================================
# 5. FINANCIAL PERFORMANCE
# ============================================================================
header("5. FINANCIAL PERFORMANCE")

# --- Q1: revenue lost to no-shows ------------------------------------------
noshow = df[df["appointment_status"] == "No-Show"]
lost_rack = noshow["consultation_fee"].sum()
avg_rev_spec = completed.groupby("specialty")["revenue_realized"].mean()
lost_realistic = noshow["specialty"].map(avg_rev_spec).sum()
realized = completed["revenue_realized"].sum()
lost_by_spec = (noshow.groupby("specialty")["consultation_fee"].sum().sort_values(ascending=False)
                .rename("lost_revenue").reset_index())
lost_by_year = noshow.groupby("appointment_year")["consultation_fee"].sum()

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
lost_by_spec["lost_m"] = lost_by_spec["lost_revenue"] / 1e6
sns.barplot(data=lost_by_spec, y="specialty", x="lost_m", hue="specialty", legend=False, ax=axes[0])
axes[0].set_title("Revenue Lost to No-Shows by Specialty (at listed fee)"); axes[0].set_xlabel("INR million"); axes[0].set_ylabel("")
comp = pd.DataFrame({"Category": ["Realised (Completed)", "Lost to no-shows"],
                     "INR": [realized / 1e6, lost_realistic / 1e6]})
sns.barplot(data=comp, x="Category", y="INR", hue="Category", legend=False, ax=axes[1])
for c in axes[1].containers:
    axes[1].bar_label(c, fmt="%.1f M", padding=2)
axes[1].set_title("Realised Revenue vs Estimated No-Show Loss"); axes[1].set_xlabel(""); axes[1].set_ylabel("INR million")
save("17_revenue_lost")
insight(f"No-shows are {len(noshow):,} appointments. At listed consultation fee that is INR {lost_rack/1e6:.1f}M of unrealised fees; "
        f"at the realistic average realised revenue per completed visit in each specialty it is about INR {lost_realistic/1e6:.1f}M "
        f"vs INR {realized/1e6:.1f}M actually realised (~{lost_realistic/(realized+lost_realistic)*100:.1f}% of potential). "
        f"Biggest loss specialty: {lost_by_spec.iloc[0]['specialty']}. "
        f"(Estimate only: assumes each no-show would have completed.)")

# --- Q2: average revenue by specialty and type -----------------------------
rev_spec = completed.groupby("specialty")["revenue_realized"].mean().sort_values(ascending=False).reset_index()
rev_type = completed.groupby("appointment_type")["revenue_realized"].mean().sort_values(ascending=False).reset_index()
fig, axes = plt.subplots(1, 2, figsize=(16, 6), gridspec_kw={"width_ratios": [2, 1]})
sns.barplot(data=rev_spec, y="specialty", x="revenue_realized", hue="specialty", legend=False, ax=axes[0])
for c in axes[0].containers:
    axes[0].bar_label(c, fmt="%.0f", padding=2, fontsize=8)
axes[0].set_title("Average Revenue per Completed Appointment - Specialty"); axes[0].set_xlabel("INR"); axes[0].set_ylabel("")
sns.barplot(data=rev_type, x="appointment_type", y="revenue_realized", hue="appointment_type", legend=False, ax=axes[1])
for c in axes[1].containers:
    axes[1].bar_label(c, fmt="%.0f", padding=2)
axes[1].set_title("By Appointment Type"); axes[1].set_xlabel(""); axes[1].set_ylabel("INR")
save("18_avg_revenue_specialty_type")
insight(f"Highest average revenue: {rev_spec.iloc[0]['specialty']} (INR {rev_spec.iloc[0]['revenue_realized']:.0f}); "
        f"lowest: {rev_spec.iloc[-1]['specialty']} (INR {rev_spec.iloc[-1]['revenue_realized']:.0f}). "
        f"By type: {rev_type.iloc[0]['appointment_type']} earns most (INR {rev_type.iloc[0]['revenue_realized']:.0f}), "
        f"{rev_type.iloc[-1]['appointment_type']} least (INR {rev_type.iloc[-1]['revenue_realized']:.0f}).")

# --- Q3: city revenue and payment mix --------------------------------------
rev_city = completed.groupby("city")["revenue_realized"].sum().sort_values(ascending=False).reset_index()
pay = completed["payment_mode"].value_counts().rename_axis("payment_mode").reset_index(name="count")
pay["pct"] = pay["count"] / pay["count"].sum() * 100
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
rev_city["rev_m"] = rev_city["revenue_realized"] / 1e6
sns.barplot(data=rev_city, y="city", x="rev_m", hue="city", legend=False, ax=axes[0])
axes[0].set_title("Total Realised Revenue by City"); axes[0].set_xlabel("INR million"); axes[0].set_ylabel("")
sns.barplot(data=pay, x="payment_mode", y="pct", hue="payment_mode", legend=False, ax=axes[1])
for c in axes[1].containers:
    axes[1].bar_label(c, fmt="%.1f%%", padding=2)
axes[1].set_title("Payment Mode Mix (Completed)"); axes[1].set_xlabel(""); axes[1].set_ylabel("% of completed")
axes[1].tick_params(axis="x", rotation=30)
save("19_city_revenue_payment_mix")
insight(f"Top revenue cities: {', '.join(rev_city['city'].head(3))} "
        f"(together {rev_city['revenue_realized'].head(3).sum() / rev_city['revenue_realized'].sum() * 100:.0f}% of revenue). "
        f"Payment mix: {pay.iloc[0]['payment_mode']} leads ({pay.iloc[0]['pct']:.1f}%), then {pay.iloc[1]['payment_mode']} ({pay.iloc[1]['pct']:.1f}%).")

# --- Q4: insurance vs out of pocket ----------------------------------------
ins = completed.groupby("insurance_coverage")[["actual_fee_charged", "insurance_covered_amount", "patient_out_of_pocket", "revenue_realized"]].mean()
prov = completed[completed["insurance_coverage"] == "Yes"].groupby("insurance_provider")[
    ["insurance_covered_amount", "patient_out_of_pocket"]].mean()
print(ins.round(0)); print(prov.round(0))
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
ins[["insurance_covered_amount", "patient_out_of_pocket"]].plot(kind="bar", stacked=True, ax=axes[0])
axes[0].set_title("Average Fee Split: Insurer vs Patient"); axes[0].set_xlabel("Has insurance?"); axes[0].set_ylabel("INR")
axes[0].tick_params(axis="x", rotation=0)
prov.plot(kind="bar", stacked=True, ax=axes[1])
axes[1].set_title("By Insurance Provider (insured patients)"); axes[1].set_xlabel(""); axes[1].set_ylabel("INR")
axes[1].tick_params(axis="x", rotation=20)
save("20_insurance_out_of_pocket")
oop_ins = ins.loc["Yes", "patient_out_of_pocket"]; oop_no = ins.loc["No", "patient_out_of_pocket"]
insight(f"Insured patients pay INR {oop_ins:.0f} out of pocket on average vs INR {oop_no:.0f} for uninsured "
        f"({(1 - oop_ins / oop_no) * 100:.0f}% lower). Insurers cover on average INR {ins.loc['Yes','insurance_covered_amount']:.0f} "
        f"per insured visit. (Data note: for insured rows revenue_realized equals the patient out-of-pocket amount, "
        f"so Apollo's realised revenue on insured visits is {ins.loc['Yes','revenue_realized']:.0f} vs {ins.loc['No','revenue_realized']:.0f} uninsured.)")


# ============================================================================
# 6. DOCTOR UTILISATION AND SERVICE QUALITY
# ============================================================================
header("6. DOCTOR UTILISATION AND SERVICE QUALITY")

# --- Q1: utilisation by specialty ------------------------------------------
util = completed.groupby("specialty")["doctor_utilization_pct"].mean().sort_values(ascending=False).reset_index()
plt.figure(figsize=(9, 6))
ax = sns.barplot(data=util, y="specialty", x="doctor_utilization_pct", hue="specialty", legend=False)
for c in ax.containers:
    ax.bar_label(c, fmt="%.1f%%", padding=2, fontsize=8)
ax.set_title("Average Doctor Utilisation by Specialty"); ax.set_xlabel("Utilisation (%)"); ax.set_ylabel("")
save("21_doctor_utilisation")
insight(f"Highest utilisation: {util.iloc[0]['specialty']} ({util.iloc[0]['doctor_utilization_pct']:.1f}%); "
        f"lowest: {util.iloc[-1]['specialty']} ({util.iloc[-1]['doctor_utilization_pct']:.1f}%). "
        f"Gap is only {util.iloc[0]['doctor_utilization_pct'] - util.iloc[-1]['doctor_utilization_pct']:.1f} pts, so utilisation is "
        f"nearly uniform across specialties - no specialty is clearly over- or under-used.")

# --- Q2: wait times ---------------------------------------------------------
wait_spec = completed.groupby("specialty")["wait_time_minutes"].mean().sort_values(ascending=False).reset_index()
wait_tod = completed.groupby("time_of_day")["wait_time_minutes"].mean().reindex(["Morning", "Afternoon", "Evening"]).reset_index()
wait_hour = completed.groupby("appointment_hour")["wait_time_minutes"].mean().reset_index()
fig, axes = plt.subplots(1, 3, figsize=(18, 5), gridspec_kw={"width_ratios": [2, 1, 1.5]})
sns.barplot(data=wait_spec, y="specialty", x="wait_time_minutes", hue="specialty", legend=False, ax=axes[0])
axes[0].set_title("Avg Wait (min) by Specialty"); axes[0].set_xlabel("Minutes"); axes[0].set_ylabel("")
sns.barplot(data=wait_tod, x="time_of_day", y="wait_time_minutes", hue="time_of_day", legend=False, ax=axes[1])
for c in axes[1].containers:
    axes[1].bar_label(c, fmt="%.1f", padding=2)
axes[1].set_title("Avg Wait by Time of Day"); axes[1].set_xlabel(""); axes[1].set_ylabel("Minutes")
sns.lineplot(data=wait_hour, x="appointment_hour", y="wait_time_minutes", marker="o", ax=axes[2])
axes[2].set_title("Avg Wait by Hour"); axes[2].set_xlabel("Hour of day"); axes[2].set_ylabel("Minutes")
save("22_wait_times")
insight(f"Average wait is {completed['wait_time_minutes'].mean():.1f} min. Longest by specialty: {wait_spec.iloc[0]['specialty']} "
        f"({wait_spec.iloc[0]['wait_time_minutes']:.1f}), shortest: {wait_spec.iloc[-1]['specialty']} ({wait_spec.iloc[-1]['wait_time_minutes']:.1f}). "
        f"By time of day: Morning {wait_tod.iloc[0]['wait_time_minutes']:.1f}, Afternoon {wait_tod.iloc[1]['wait_time_minutes']:.1f}, "
        f"Evening {wait_tod.iloc[2]['wait_time_minutes']:.1f} min - differences are under a minute, so waits do not vary meaningfully.")

# --- Q3: duration vs satisfaction ------------------------------------------
cs = completed[["consultation_duration_min", "patient_satisfaction_score", "wait_time_minutes"]].dropna()
corr_ds = cs["consultation_duration_min"].corr(cs["patient_satisfaction_score"])
corr_ws = cs["wait_time_minutes"].corr(cs["patient_satisfaction_score"])
cs["dur_bucket"] = pd.cut(cs["consultation_duration_min"], bins=[0, 10, 20, 30, 40, 200],
                          labels=["<=10", "11-20", "21-30", "31-40", "40+"])
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
sns.regplot(data=cs.sample(5000, random_state=1), x="consultation_duration_min", y="patient_satisfaction_score",
            scatter_kws={"alpha": 0.25, "s": 10}, line_kws={"color": "red"}, ax=axes[0])
axes[0].set_title(f"Duration vs Satisfaction (r = {corr_ds:.2f}, 5,000-row sample)")
axes[0].set_xlabel("Consultation duration (min)"); axes[0].set_ylabel("Satisfaction (1-5)")
sns.barplot(data=cs, x="dur_bucket", y="patient_satisfaction_score", hue="dur_bucket", legend=False, ax=axes[1])
for c in axes[1].containers:
    axes[1].bar_label(c, fmt="%.2f", padding=2)
axes[1].set_title("Avg Satisfaction by Consultation Length"); axes[1].set_xlabel("Minutes"); axes[1].set_ylabel("Satisfaction")
axes[1].set_ylim(cs["patient_satisfaction_score"].mean() - 1, 5)
save("23_duration_vs_satisfaction")
insight(f"Correlation between consultation duration and satisfaction is {corr_ds:.2f} "
        f"({'weak' if abs(corr_ds) < 0.3 else 'moderate/strong'}); wait time vs satisfaction is {corr_ws:.2f}. "
        f"Average satisfaction is {cs['patient_satisfaction_score'].mean():.2f}/5.")

# --- Q4: experience vs fee (doctor dim) ------------------------------------
corr_ef = doc["experience_years"].corr(doc["consultation_fee"])
doc["exp_band"] = pd.cut(doc["experience_years"], bins=[0, 5, 10, 15, 20, 40], labels=["0-5", "6-10", "11-15", "16-20", "20+"])
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
sns.regplot(data=doc, x="experience_years", y="consultation_fee", scatter_kws={"alpha": 0.5},
            line_kws={"color": "red"}, ax=axes[0])
axes[0].set_title(f"Doctor Experience vs Consultation Fee (r = {corr_ef:.2f}, n={len(doc)})")
axes[0].set_xlabel("Experience (years)"); axes[0].set_ylabel("Fee (INR)")
band = doc.groupby("exp_band", observed=True)["consultation_fee"].mean().reset_index()
sns.barplot(data=band, x="exp_band", y="consultation_fee", hue="exp_band", legend=False, ax=axes[1])
for c in axes[1].containers:
    axes[1].bar_label(c, fmt="%.0f", padding=2)
axes[1].set_title("Average Fee by Experience Band"); axes[1].set_xlabel("Years of experience"); axes[1].set_ylabel("Fee (INR)")
save("24_experience_vs_fee")
within = doc.groupby("specialty").apply(lambda g: g["experience_years"].corr(g["consultation_fee"]), include_groups=False)
insight(f"Experience and fee correlation is {corr_ef:.2f} across all {len(doc)} doctors. "
        f"Average fee rises from INR {band.iloc[0]['consultation_fee']:.0f} (0-5 yrs) to INR {band.iloc[-1]['consultation_fee']:.0f} (20+ yrs). "
        f"Within a specialty the correlation averages {within.mean():.2f} - specialty mix drives much of the overall fee spread.")

print("\nDone. Charts saved in ./charts")
