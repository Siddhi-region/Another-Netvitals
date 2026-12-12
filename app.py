import html
import json
import time
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------- page setup
st.set_page_config(
    page_title="NetVitals - early-warning review workflow",
    page_icon="🩺",
    layout="wide",
)

DATA = Path(__file__).parent / "data"
SCENARIOS = {1: "Normal trend", 2: "Alert example", 3: "Missing / noisy data"}
TICK_SECONDS = 0.8          # real seconds per replay step (1 step = one 15-minute reading)
DISCLAIMER = ("Prototype using simulated data to illustrate a workflow. Not a medical device. "
              "It does not diagnose, prescribe or contact emergency services. Any benefit is a "
              "hypothesis that would need clinical validation.")

KIND_TITLES = {
    "urgent_review": "Urgent low glucose",
    "review_low": "Low glucose",
    "rapid_fall": "Glucose falling fast",
    "review_high": "High glucose outside the meal window",
    "rapid_rise_unlogged": "Rapid rise with no meal logged",
    "above_baseline": "Glucose above the usual level",
    "data_unavailable": "Device data gap",
}
KIND_CHIPS = {
    "urgent_review": "Urgent low", "review_low": "Below low limit", "rapid_fall": "Falling fast",
    "review_high": "High, no recent meal", "rapid_rise_unlogged": "Rising fast, no meal",
    "above_baseline": "Above usual level",
}


# ---------------------------------------------------------------- data
@st.cache_data
def load_data():
    readings = pd.read_csv(DATA / "readings.csv", parse_dates=["timestamp"])
    meals = pd.read_csv(DATA / "meals.csv", parse_dates=["timestamp"])
    queue = pd.read_csv(DATA / "alert_queue.csv",
                        parse_dates=["created_at", "end", "acknowledged_at", "recorded_at", "reminder_at"])
    comparison = pd.read_csv(DATA / "detector_comparison.csv")
    meta = json.loads((DATA / "meta.json").read_text(encoding="utf-8"))
    return readings, meals, queue, comparison, meta


readings, meals, queue, comparison, meta = load_data()
TH = meta["thresholds"]
STEPS = meta["next_steps"]
ESC_MIN = TH["ack_timeout_min"]
STEP_MIN = TH["reading_interval_min"]

# ---------------------------------------------------------------- styling
st.markdown(
    """
    <style>
    .block-container {padding-top: 1.2rem; max-width: 1250px;}
    h1, h2, h3, h4 {letter-spacing: -0.01em;}
    .topbar {display:flex; flex-wrap:wrap; gap:8px 18px; align-items:center; justify-content:space-between;
             padding: 4px 0 10px 0; border-bottom: 1px solid #D9E3DF; margin-bottom: 10px;}
    .topbar h1 {font-size: 22px; margin: 0; padding: 0;}
    .sub {color:#5D6F76; font-size: 13px;}
    .badge {font-size:12px; font-weight:700; padding:3px 10px; border-radius:99px; background:#FFF4D6;
            color:#8A5A00; border:1px solid #8A5A00; white-space:nowrap;}
    .statusline {font-weight:700; font-size:15px;}
    .chip {font-size:12px; padding:2px 9px; border-radius:99px; background:rgba(14,124,123,.13);
           color:#0E7C7B; font-weight:600; white-space:nowrap;}
    .chip.bad {background:#FDE8E6; color:#B3302A;}
    .chip.gap {background:#FFF4D6; color:#8A5A00;}
    .sig-head {display:flex; justify-content:space-between; align-items:baseline; gap:10px; flex-wrap:wrap;}
    .sig-head b {font-size:15px;}
    .val {font-size:28px; font-weight:700;}
    .unit {font-size:13px; color:#5D6F76; margin-left:4px;}
    .cap {font-size:12px; color:#5D6F76; margin: 2px 0 6px 0;}
    .alert-card {border-left:5px solid #1D5FA8; background:#E6F0FB; border-radius:8px; padding:10px 12px; margin:6px 0 6px 0;}
    .alert-card.review {border-color:#8A5A00; background:#FFF4D6;}
    .alert-card.priority {border-color:#B3302A; background:#FDE8E6;}
    .alert-card.done {opacity:.65;}
    .alert-card p {margin:4px 0; font-size:13.5px;}
    .warn {color:#B3302A; font-weight:600;}
    .logline {font-size:12.5px; margin: 0 0 5px 0;}
    .tag {font-size:11px; font-weight:700; padding:1px 6px; border-radius:4px; background:#FFF4D6; color:#8A5A00; margin-left:6px;}
    .pbox {border-left:5px solid #0E7C7B; background:rgba(14,124,123,.13); padding:12px 16px; border-radius:8px;}
    .pbox.review {border-color:#8A5A00; background:#FFF4D6;}
    .pbox.paused {border-color:#5D6F76; background:#E5E7EB;}
    .msg {font-size:17px; line-height:1.55; padding:4px 0;}
    .flow {display:flex; flex-wrap:wrap; gap:6px; align-items:stretch; margin:8px 0;}
    .flow div {border:1px solid #0E7C7B; border-radius:8px; padding:8px 10px; font-size:13px; flex:1 1 130px;
               background:rgba(14,124,123,.13);}
    .flow i {align-self:center; font-style:normal; color:#5D6F76;}
    .fine {font-size:12px; color:#5D6F76; padding: 8px 0 24px 0;}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- session state
ss = st.session_state
ss.setdefault("consent_state", "pending")   # pending -> given -> withdrawn
ss.setdefault("day", 1)
ss.setdefault("pos", 0)
ss.setdefault("playing", False)
ss.setdefault("alert_state", {})            # alert_id -> {"status", "ack_t", "done_t", "step"}
ss.setdefault("events", [])                 # consent events: {"t": Timestamp, "text": str}
ss.setdefault("last_tick", 0.0)
ss.setdefault("show_eval", False)


def day_frame(day):
    return readings[readings["day"] == day].reset_index(drop=True)


def labels_for(day):
    return day_frame(day)["timestamp"].dt.strftime("%H:%M").tolist()


def now_ts():
    d = day_frame(ss.day)
    return d["timestamp"].iloc[min(ss.pos, len(d) - 1)]


def hhmm(ts):
    return pd.Timestamp(ts).strftime("%H:%M")


# ---------------------------------------------------------------- callbacks
def pick_scenario(day):
    ss.day = day
    ss.pos = 0
    ss.alert_state = {}
    ss.events = [e for e in ss.events if e.get("keep")]
    ss.playing = ss.consent_state == "given"


def toggle_play():
    n = len(day_frame(ss.day))
    if ss.pos >= n - 1:
        ss.pos = 0
        ss.alert_state = {}
        ss.playing = True
    else:
        ss.playing = not ss.playing


def reset_all():
    ss.pos = 0
    ss.alert_state = {}
    ss.events = []
    ss.playing = ss.consent_state == "given"


def on_slide():
    labels = labels_for(ss.day)
    ss.pos = labels.index(ss.pos_sel)


def start_demo():
    ss.consent_state = "given"
    ss.events.append({"t": now_ts(), "text": "Mock consent given (demo).", "keep": True})
    ss.playing = True


def withdraw():
    ss.consent_state = "withdrawn"
    ss.playing = False
    ss.events.append({"t": now_ts(), "text": "Consent withdrawn: monitoring paused.", "keep": True})


def ask_consent_again():
    ss.consent_state = "pending"


# ---------------------------------------------------------------- title bar
status_slot = None
st.markdown(
    f"""<div class="topbar">
    <div><h1>NetVitals <span class="sub">early-warning review workflow</span></h1>
    <div class="sub">{html.escape(meta['patient_name'])} · adult with diabetes, monitored at home by a family caregiver</div></div>
    <div><span class="badge">SIMULATED DATA · DEMO ONLY</span></div></div>""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- consent gate
if ss.consent_state == "pending":
    left, mid, right = st.columns([1, 1.6, 1])
    with mid:
        with st.container(border=True):
            st.subheader("Mock consent (demo)")
            st.write(f"In this demo, **{meta['patient_name']}** agrees to share these **synthetic** readings with the caregiver:")
            st.markdown("- Glucose readings\n- Meal log\n- Missing-data status")
            st.caption(
                "Purpose: earlier visibility for the caregiver. Alerts are prompts for review, not diagnoses. "
                "Consent can be withdrawn at any time in the Patient view. Nothing here is stored or sent anywhere."
            )
            agree = st.checkbox("I understand and agree (demo)")
            st.button("Start demo", type="primary", disabled=not agree, on_click=start_demo)
    st.markdown(f'<p class="fine">{DISCLAIMER}</p>', unsafe_allow_html=True)
    st.stop()

# ---------------------------------------------------------------- replay bar
st.caption("Replay synthetic readings")
bar = st.columns([1.2, 1.2, 1.5, 0.9, 0.9, 2])
for col, (d, label) in zip(bar[:3], SCENARIOS.items()):
    col.button(label, key=f"scn_{d}", on_click=pick_scenario, args=(d,),
               type="primary" if ss.day == d else "secondary", width="stretch")
n_steps = len(day_frame(ss.day))
play_label = "Replay again" if ss.pos >= n_steps - 1 else ("Pause" if ss.playing else "Resume")
bar[3].button(play_label, key="play", on_click=toggle_play, width="stretch",
              disabled=ss.consent_state != "given")
bar[4].button("Reset", key="reset", on_click=reset_all, width="stretch")
bar[5].caption("1 step = one 15-minute reading. After consent is given the replay plays automatically.")


# ---------------------------------------------------------------- helpers for the live view
def alerts_at(day_df, now):
    d0 = day_df["timestamp"].dt.date.iloc[0]
    q = queue[queue["created_at"].dt.date == d0]
    return q[q["created_at"] <= now].sort_values("created_at", ascending=False)


def is_active(a, now):
    return now <= a["end"] + pd.Timedelta(minutes=2 * STEP_MIN)


def alert_status(a):
    return ss.alert_state.get(a["alert_id"], {}).get("status", "new")


def derived_events(day_df, now):
    ev = list(ss.events)
    for _, a in alerts_at(day_df, now).iterrows():
        title = KIND_TITLES.get(a["kind"], a["kind"])
        who = "caregiver"
        ev.append({"t": a["created_at"],
                   "text": f"Simulated in-app notification to {who}: {title}. No SMS, call or alarm is sent."})
        st_ = ss.alert_state.get(a["alert_id"], {})
        esc_t = a["created_at"] + pd.Timedelta(minutes=ESC_MIN)
        if a["level"] != "info" and now >= esc_t and (not st_ or st_["ack_t"] > esc_t):
            ev.append({"t": esc_t, "text": f"Not acknowledged after {ESC_MIN} min: reminder to backup contact (simulated)."})
    return sorted(ev, key=lambda e: e["t"], reverse=True)[:6]


def overall_status(day_df, now):
    if ss.consent_state != "given":
        return "Monitoring paused: no consent", "paused"
    health = data = False
    for _, a in alerts_at(day_df, now).iterrows():
        if not is_active(a, now):
            continue
        if a["level"] == "info":
            data = True
        elif alert_status(a) != "done":
            health = True
    if health:
        return "Review suggested", "review"
    if data:
        return "Data unavailable", "review"
    return "Within personal baseline", "ok"


def patient_text(day_df, now, row):
    if ss.consent_state != "given":
        return ("Monitoring is paused because consent has been withdrawn. "
                "Your caregiver is not receiving readings.")
    state, _ = overall_status(day_df, now)
    if state == "Review suggested":
        return ("Your caregiver has been asked to review your recent readings. This is not a diagnosis. "
                "Please follow your agreed care plan. If you feel unwell, contact your care team or your local emergency number.")
    if state == "Data unavailable":
        return ("We haven't received usable readings from your sensor recently. "
                "Please check that it is on, attached and working.")
    if "expected_meal_rise" in (row["rule_state"], row["roll_state"]):
        return ("Your readings are being shared with your caregiver. Your reading is a little higher after "
                "the meal you logged. Nothing is needed from you right now.")
    return "Your readings are being shared with your caregiver. Nothing is needed from you right now."


def style_fig(fig, x0, x1, height=170):
    fig.update_layout(
        template="plotly_white", height=height, margin=dict(l=6, r=6, t=6, b=6), showlegend=False,
        xaxis=dict(range=[x0, x1], tickformat="%H:%M", showgrid=False),
        yaxis=dict(showgrid=True, gridcolor="#E4EBE8", zeroline=False),
        hovermode="x unified", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def add_gaps(fig, vis, ymin, ymax):
    gap = vis[vis["dq_status"] == "data_unavailable"]
    if len(gap):
        fig.add_shape(type="rect", x0=gap["timestamp"].min(), x1=gap["timestamp"].max() + pd.Timedelta(minutes=STEP_MIN),
                      y0=ymin, y1=ymax, fillcolor="rgba(138,90,0,0.18)", line_width=0, layer="below")


def glucose_chart(d, vis, day_meals, now):
    fig = go.Figure()
    sd = vis["roll_std"].clip(lower=3)
    upper = vis["roll_median"] + 2.5 * sd
    lower = vis["roll_median"] - 2.5 * sd
    fig.add_trace(go.Scatter(x=vis["timestamp"], y=lower, mode="lines", line=dict(width=0), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=vis["timestamp"], y=upper, mode="lines", line=dict(width=0), fill="tonexty",
                             fillcolor="rgba(14,124,123,0.13)", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=vis["timestamp"], y=vis["roll_median"], mode="lines",
                             line=dict(color="#5D6F76", width=1, dash="dot"), name="Personal baseline",
                             hovertemplate="baseline %{y:.0f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=vis["timestamp"], y=vis["glucose_clean"], mode="lines",
                             line=dict(color="#0E7C7B", width=2.4), connectgaps=False, name="Glucose",
                             hovertemplate="%{y:.0f} mg/dL<extra></extra>"))
    bad = vis[vis["alert_kind"].notna() & (vis["alert_kind"] != "data_unavailable")]
    fig.add_trace(go.Scatter(x=bad["timestamp"], y=bad["glucose_clean"], mode="markers",
                             marker=dict(color="#B3302A", size=8), name="Review suggested",
                             hovertemplate="%{y:.0f} mg/dL - review suggested<extra></extra>"))
    err = vis[vis["dq_status"] == "implausible"]
    fig.add_trace(go.Scatter(x=err["timestamp"], y=[40] * len(err), mode="markers",
                             marker=dict(color="#14232B", size=9, symbol="x"), name="Ignored",
                             hovertemplate="Impossible reading ignored<extra></extra>"))
    add_gaps(fig, vis, 30, 260)
    for _, m in day_meals[day_meals["timestamp"] <= now].iterrows():
        fig.add_shape(type="line", x0=m["timestamp"], x1=m["timestamp"], y0=30, y1=250,
                      line=dict(color="#2D7A4B", width=1.2, dash="dot"))
        fig.add_annotation(x=m["timestamp"], y=255, text=f"🍽 {m['meal']}", showarrow=False,
                           xanchor="left", font=dict(size=10, color="#2D7A4B"))
    for val, color in [(TH["low"], "#B3302A"), (TH["high"], "#8A5A00")]:
        fig.add_hline(y=val, line=dict(color=color, width=1, dash="dash"), opacity=0.5)
    fig = style_fig(fig, d["timestamp"].min(), d["timestamp"].max(), height=210)
    fig.update_yaxes(range=[30, 265])
    return fig


def rate_chart(d, vis):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=vis["timestamp"], y=vis["rate"] * 30, mode="lines",
                             line=dict(color="#0E7C7B", width=2), connectgaps=False,
                             hovertemplate="%{y:+.0f} mg/dL per 30 min<extra></extra>"))
    add_gaps(fig, vis, -90, 90)
    fig.add_hline(y=TH["fall_rate"] * 30, line=dict(color="#B3302A", width=1, dash="dash"), opacity=0.5)
    fig.add_hline(y=TH["rise_rate"] * 30, line=dict(color="#8A5A00", width=1, dash="dash"), opacity=0.5)
    fig = style_fig(fig, d["timestamp"].min(), d["timestamp"].max(), height=140)
    fig.update_yaxes(range=[-90, 90])
    return fig


def meal_chart(d, vis):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=vis["timestamp"], y=vis["mins_since_meal"], mode="lines",
                             line=dict(color="#0E7C7B", width=2, shape="hv"),
                             hovertemplate="%{y:.0f} min since last meal<extra></extra>"))
    fig.add_hline(y=TH["meal_window_min"], line=dict(color="#2D7A4B", width=1, dash="dash"), opacity=0.6)
    fig = style_fig(fig, d["timestamp"].min(), d["timestamp"].max(), height=140)
    fig.update_yaxes(range=[0, 500])
    return fig


def signal_card(title, value, unit, chip_text, chip_cls, fig, key):
    with st.container(border=True):
        st.markdown(
            f"""<div class="sig-head"><b>{title}</b><span class="chip {chip_cls}">{html.escape(chip_text)}</span></div>
            <div><span class="val">{value}</span><span class="unit">{unit}</span></div>""",
            unsafe_allow_html=True,
        )
        st.plotly_chart(fig, width="stretch", key=key, config={"displayModeBar": False})


def hm(minutes):
    minutes = int(minutes)
    return f"{minutes // 60} h {minutes % 60:02d} min" if minutes >= 60 else f"{minutes} min"


# ---------------------------------------------------------------- the live view (auto-updating)
run_every = f"{TICK_SECONDS}s" if (ss.consent_state == "given" and ss.playing) else None


@st.fragment(run_every=run_every)
def live_view():
    d = day_frame(ss.day)
    n = len(d)

    # advance the replay by one step (only on timer reruns)
    if ss.consent_state == "given" and ss.playing and time.time() - ss.last_tick >= TICK_SECONDS * 0.75:
        if ss.pos < n - 1:
            ss.pos += 1
            ss.last_tick = time.time()
        if ss.pos >= n - 1:
            ss.playing = False
            st.rerun()          # full rerun so the timer stops and the button says "Replay again"

    pos = min(ss.pos, n - 1)
    vis = d.iloc[: pos + 1]
    row = vis.iloc[-1]
    now = row["timestamp"]
    day_meals = meals[meals["timestamp"].dt.date == d["timestamp"].dt.date.iloc[0]]

    state_text, state_cls = overall_status(d, now)
    colour = {"ok": "#2D7A4B", "review": "#8A5A00", "paused": "#5D6F76"}[state_cls]
    st.markdown(
        f"""<p class="statusline" style="color:{colour};">● {state_text}
        <span class="sub" style="font-weight:400;"> &nbsp; {SCENARIOS[ss.day]} · {now:%d %b} · {now:%H:%M}</span></p>""",
        unsafe_allow_html=True,
    )

    labels = labels_for(ss.day)
    ss["pos_sel"] = labels[pos]
    st.select_slider("Replay position", options=labels, key="pos_sel", on_change=on_slide)

    tab_care, tab_pat, tab_about = st.tabs(["Caregiver view", "Patient view", "About & evaluation"])

    # ------------------------------------------------------------ caregiver view
    with tab_care:
        if ss.consent_state != "given":
            st.warning("Monitoring is paused because consent has been withdrawn. "
                       "Give consent again in the Patient view to resume.")
        left, right = st.columns([1.5, 1], gap="large")

        with left:
            # signal 1: glucose
            dq = row["dq_status"]
            if dq == "data_unavailable":
                chip, cls, value = "Data unavailable (not assumed normal)", "gap", "—"
            elif dq == "implausible":
                chip, cls, value = "Implausible reading ignored", "gap", "—"
            elif dq == "short_gap":
                chip, cls, value = "Reading missing", "gap", "—"
            else:
                value = f"{row['glucose_clean']:.0f}"
                kind = row["alert_kind"]
                if isinstance(kind, str) and kind != "data_unavailable":
                    chip, cls = KIND_CHIPS.get(kind, "Review suggested"), "bad"
                elif "expected_meal_rise" in (row["rule_state"], row["roll_state"]):
                    chip, cls = "Expected after logged meal", ""
                else:
                    chip, cls = "within personal range", ""
            signal_card("Glucose", value, "mg/dL", chip, cls, glucose_chart(d, vis, day_meals, now), "g_chart")

            # signal 2: rate of change
            if dq != "ok" or pd.isna(row["rate"]):
                chip, cls, value = "Not assessed (data issue)", "gap", "—"
            else:
                r30 = row["rate"] * 30
                value = f"{r30:+.0f}"
                if row["rate"] <= TH["fall_rate"]:
                    chip, cls = "Falling fast", "bad"
                elif row["rate"] >= TH["rise_rate"]:
                    chip, cls = ("Rising after meal", "") if row["mins_since_meal"] <= TH["meal_window_min"] else ("Rising fast", "bad")
                else:
                    chip, cls = "steady", ""
            signal_card("Rate of change", value, "mg/dL per 30 min", chip, cls, rate_chart(d, vis), "r_chart")

            # signal 3: meal log
            mins = row["mins_since_meal"]
            if mins >= 480:
                value, chip, cls = "none logged", "No recent meal logged", "gap"
            else:
                value = hm(mins)
                chip, cls = (("inside meal window", "") if mins <= TH["meal_window_min"] else ("outside meal window", "gap"))
            signal_card("Time since last logged meal", value, "", chip, cls, meal_chart(d, vis), "m_chart")

            st.markdown(
                '<p class="cap">Shaded band = this patient’s learned normal range. Dotted line = personal baseline. '
                'Amber blocks = no usable reading. Green dotted lines = logged meals. 1 step = one 15-minute reading.</p>',
                unsafe_allow_html=True,
            )

        with right:
            with st.container(border=True):
                st.markdown("**Alert queue**")
                shown = alerts_at(d, now)
                if shown.empty:
                    st.caption("No alerts. Replay the “Alert example” to see the review flow.")
                for _, a in shown.iterrows():
                    aid = a["alert_id"]
                    s = ss.alert_state.get(aid, {"status": "new"})
                    active = is_active(a, now)
                    esc = (a["level"] != "info" and s["status"] == "new"
                           and now >= a["created_at"] + pd.Timedelta(minutes=ESC_MIN))
                    back = "" if active else " · readings back near baseline"
                    warn = (f'<p class="warn">Not acknowledged for {ESC_MIN} min: reminder sent to backup contact (simulated).</p>'
                            if esc else "")
                    st.markdown(
                        f"""<div class="alert-card {a['level']}{' done' if s['status'] == 'done' else ''}">
                        <b>{html.escape(KIND_TITLES.get(a['kind'], a['kind']))} · {hhmm(a['created_at'])}{back}</b>
                        <p>{html.escape(a['reason'])}</p>
                        <p class="cap">Prompt for review, not a diagnosis.</p>{warn}</div>""",
                        unsafe_allow_html=True,
                    )
                    if s["status"] == "new":
                        if st.button("Acknowledge", key=f"ack_{aid}", type="primary",
                                     disabled=ss.consent_state != "given"):
                            ss.alert_state[aid] = {"status": "ack", "ack_t": now, "step": STEPS[0]}
                            st.rerun(scope="fragment")
                    elif s["status"] == "ack":
                        st.caption(f"Acknowledged {hhmm(s['ack_t'])}")
                        st.selectbox("Next step", STEPS, key=f"pick_{aid}", label_visibility="collapsed")
                        if st.button("Record next step", key=f"rec_{aid}", type="primary"):
                            ss.alert_state[aid] = {**s, "status": "done", "done_t": now, "step": ss[f"pick_{aid}"]}
                            st.rerun(scope="fragment")
                    else:
                        st.caption(f"Acknowledged {hhmm(s['ack_t'])} · recorded at {hhmm(s['done_t'])}: **{s['step']}**")

            with st.container(border=True):
                st.markdown('**Simulated notifications** <span class="tag">IN-APP ONLY</span>', unsafe_allow_html=True)
                events = derived_events(d, now)
                if not events:
                    st.caption("None yet.")
                for e in events:
                    st.markdown(f'<p class="logline"><b>{hhmm(e["t"])}</b> {html.escape(e["text"])}</p>',
                                unsafe_allow_html=True)

    # ------------------------------------------------------------ patient view
    with tab_pat:
        _, centre, _ = st.columns([1, 2.2, 1])
        with centre:
            with st.container(border=True):
                st.subheader(f"Hello, {meta['patient_name'].split(' (')[0]}")
                if ss.consent_state == "given":
                    st.caption("Sharing glucose readings, meal log and missing-data status · consent given (demo)")
                else:
                    st.caption("Consent not given")
                box = "paused" if ss.consent_state != "given" else ("review" if state_cls == "review" else "")
                st.markdown(
                    f'<div class="pbox {box}"><div class="msg">{html.escape(patient_text(d, now, row))}</div></div>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    '<p class="cap">Readings are shown to your caregiver, not interpreted here. '
                    'This view never gives a diagnosis or treatment advice.</p>',
                    unsafe_allow_html=True,
                )
                if ss.consent_state == "given":
                    if st.button("Withdraw consent", key="withdraw"):
                        withdraw()
                        st.rerun()
                else:
                    if st.button("Give consent again", key="regive", type="primary"):
                        ask_consent_again()
                        st.rerun()

    # ------------------------------------------------------------ about & evaluation
    with tab_about:
        _, centre, _ = st.columns([0.4, 3, 0.4])
        with centre:
            with st.container(border=True):
                st.subheader("Problem and scope")
                st.markdown(
                    "**Problem:** a person with diabetes can have a change in glucose that goes unnoticed until the caregiver "
                    "next checks. This prototype shows how earlier visibility could reach a caregiver as a prompt for review.\n\n"
                    "**Patient group:** adults with diabetes living at home. **Primary user:** a family caregiver, who "
                    "receives and acts on alerts. **Signals (3):** glucose, rate of change, time since the last logged meal.\n\n"
                    "**Why a personal baseline and meal log:** a person’s normal differs from the next person’s, and meals "
                    "explain many rises. Comparing each reading with that person’s own moving baseline and with the meal log "
                    "is simple to explain. Fixed thresholds and an Isolation Forest are the comparisons below."
                )
                st.markdown("##### Data flow")
                st.markdown(
                    """<div class="flow"><div>Synthetic glucose readings generated by script</div><i>→</i>
                    <div>Quality check: missing or implausible values set aside</div><i>→</i>
                    <div>Meal-aware rules and personal baseline (Isolation Forest as a secondary flag)</div><i>→</i>
                    <div>Review alert with time, signal and reason</div><i>→</i>
                    <div>Caregiver view and patient view</div></div>""",
                    unsafe_allow_html=True,
                )
                st.caption("No real devices, patient records, SMS, calls or alarms. Notifications are shown in the interface only.")
                st.markdown("##### If nobody acknowledges an alert")
                st.write(f"After {ESC_MIN} simulated minutes the queue shows a reminder to a backup contact (simulated).")
                st.markdown("##### Out of scope")
                st.write("Real wearable or CGM integration, real clinical records, diagnosis, treatment or dosing advice, "
                         "real emergency response, and any claim of preventing emergencies. Those need clinical validation.")

            with st.container(border=True):
                st.subheader("Prototype checks on synthetic data")
                st.write("Three labelled events (a night low, an unlogged meal rise, a high that does not recover) plus "
                         "sensor errors and a data gap were replayed through four detectors. The table was produced "
                         "by the backend notebook.")
                if st.button("Show evaluation", key="eval_btn", type="primary"):
                    ss.show_eval = not ss.show_eval
                if ss.show_eval:
                    st.dataframe(
                        comparison.rename(columns={
                            "detector": "Detector", "events_detected": "Planted events detected",
                            "avg_delay_min": "Avg delay (min)", "false_alert_readings": "False alert readings",
                            "false_alert_episodes": "False alert episodes"}),
                        width="stretch", hide_index=True)
                    me = meta["meal_log_effect"]
                    st.write(f"**Meal log effect:** {me['false_alert_readings_without_meal_log']} false alert readings on normal "
                             f"data without the meal log, {me['false_alert_readings_with_meal_log']} with it, "
                             "and all three planted events were still detected.")
                    st.caption("Small synthetic test set with a fixed random seed. It checks the rules and the interface "
                               "only. It does not show clinical accuracy, safety or any effect on admissions.")


live_view()

st.markdown(f'<p class="fine">{DISCLAIMER}</p>', unsafe_allow_html=True)
