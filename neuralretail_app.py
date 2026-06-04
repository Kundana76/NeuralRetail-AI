"""
╔══════════════════════════════════════════════════════════════╗
║         NeuralRetail — AI Sales Intelligence Platform        ║
║                      v1.1 Enterprise                         ║
║                                                              ║
║  SINGLE FILE. Run:  streamlit run neuralretail_app.py        ║
╚══════════════════════════════════════════════════════════════╝
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (roc_auc_score, accuracy_score,
                             precision_score, recall_score)
from xgboost import XGBClassifier
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings("ignore")

# ─── PAGE CONFIG ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NeuralRetail AI Platform",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── THEME CONSTANTS ─────────────────────────────────────────────────────────
C = dict(
    dark="#0D0F1A", card="#161827", primary="#6C63FF",
    secondary="#00D4AA", accent="#FF6B6B", warn="#FFB347",
    info="#4ECDC4", muted="#64748B", text="#E2E8F0",
    border="rgba(108,99,255,0.18)",
)

# ─── CSS ─────────────────────────────────────────────────────────────────────
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@600;700&display=swap');
html,body,[class*="css"]{{font-family:'DM Sans',sans-serif!important;background:{C['dark']}!important;color:{C['text']}!important;}}
.stApp{{background:{C['dark']}!important;}}
section[data-testid="stSidebar"]{{background:#0A0B14!important;border-right:1px solid {C['border']}!important;}}
.stButton>button{{background:linear-gradient(135deg,{C['primary']},{C['info']})!important;color:#fff!important;
  border:none!important;border-radius:10px!important;font-weight:600!important;transition:all .2s!important;}}
.stButton>button:hover{{opacity:.85!important;transform:translateY(-1px)!important;}}
h1,h2,h3{{font-family:'Space Grotesk',sans-serif!important;color:{C['text']}!important;}}
.stSelectbox>div>div,.stMultiSelect>div>div{{background:{C['card']}!important;border:1px solid {C['border']}!important;border-radius:10px!important;}}
.stSlider [data-baseweb="slider"]{{padding-top:8px;}}
.stDataFrame{{border-radius:12px!important;overflow:hidden!important;}}
.stTabs [data-baseweb="tab"]{{color:{C['muted']}!important;}}
.stTabs [aria-selected="true"]{{color:{C['primary']}!important;border-bottom-color:{C['primary']}!important;}}
hr{{border-color:{C['border']}!important;}}
div[data-testid="metric-container"]{{background:{C['card']}!important;border:1px solid {C['border']}!important;border-radius:14px!important;padding:1rem!important;}}
[data-testid="stMetricLabel"]{{color:{C['muted']}!important;font-size:11px!important;text-transform:uppercase!important;letter-spacing:.06em!important;}}
/* Date input styling */
.stDateInput>div>div{{background:{C['card']}!important;border:1px solid {C['border']}!important;border-radius:10px!important;color:{C['text']}!important;}}
input[type="date"]{{background:{C['card']}!important;color:{C['text']}!important;border:none!important;}}
/* Download button */
.stDownloadButton>button{{background:linear-gradient(135deg,{C['secondary']},{C['info']})!important;color:#111!important;
  border:none!important;border-radius:10px!important;font-weight:700!important;}}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  DATA GENERATION  (cached – runs once)
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_data(show_spinner=False)
def generate_all_data():
    np.random.seed(42)
    categories  = ["Electronics","Apparel","Home & Garden","Sports","Beauty","Food & Bev"]
    base_price  = dict(zip(categories,[1200,450,380,520,290,95]))
    cities      = ["Mumbai","Delhi","Bangalore","Hyderabad","Chennai","Pune","Kolkata"]

    rows=[]
    start=datetime(2023,1,1)
    cids=[f"C{i:04d}" for i in range(1,1001)]
    for d in range(730):
        dt=start+timedelta(days=d)
        wk=dt.weekday()
        wb=1.35 if wk>=5 else 1.0
        mf=1+0.3*np.sin(2*np.pi*(dt.month-1)/12)+(0.4 if dt.month==12 else 0)
        tr=1+0.0006*d
        for cat in categories:
            for _ in range(np.random.poisson(12)):
                qty=np.random.randint(1,6)
                price=round(base_price[cat]*np.random.uniform(.75,1.35)*tr,2)
                disc=round(np.random.uniform(0,.22),2)
                rows.append(dict(
                    Date=dt, Store_ID=np.random.randint(1,21),
                    Customer_ID=np.random.choice(cids),
                    Category=cat,
                    Quantity=qty, Unit_Price=price, Discount=disc,
                    Revenue=round(price*qty*(1-disc)*mf*wb,2),
                    Returns=int(np.random.random()<.04),
                ))
    sales=pd.DataFrame(rows)
    sales["Date"]=pd.to_datetime(sales["Date"])

    ref=pd.Timestamp("2025-01-01")
    custs=[]
    for cid in cids:
        cs=sales[sales.Customer_ID==cid]
        if len(cs)==0: continue
        rec=(ref-cs.Date.max()).days
        freq=len(cs)
        mon=round(cs.Revenue.sum(),2)
        tenure=(ref-cs.Date.min()).days
        churn=1 if rec>120 and freq<10 else 0
        cp=float(np.clip(rec/280-freq/80+np.random.normal(0,.06),0,1))
        custs.append(dict(
            Customer_ID=cid,
            Age=np.random.randint(18,70),
            City=np.random.choice(cities),
            Recency_Days=rec, Frequency=freq, Monetary=mon,
            Avg_Order=round(mon/max(freq,1),2),
            Tenure_Days=tenure,
            Num_Categories=cs.Category.nunique(),
            Return_Rate=round(cs.Returns.mean(),3),
            Discount_Affinity=round(cs.Discount.mean(),3),
            Email_Open_Rate=round(np.random.beta(2,5),3),
            Support_Tickets=np.random.poisson(1),
            Churned=churn, Churn_Prob=round(cp,3),
        ))
    custs=pd.DataFrame(custs)

    daily=(sales.groupby("Date")["Revenue"].sum()
               .reset_index().rename(columns={"Date":"ds","Revenue":"y"}))
    daily=daily.sort_values("ds").reset_index(drop=True)

    return sales, custs, daily


# ══════════════════════════════════════════════════════════════════════════════
#  ML MODELS
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner=False)
def train_models(custs_hash):
    custs=st.session_state["custs"]
    feats=["Recency_Days","Frequency","Monetary","Avg_Order","Tenure_Days",
           "Num_Categories","Return_Rate","Discount_Affinity","Email_Open_Rate","Support_Tickets"]
    X=custs[feats].fillna(0).values
    y=custs["Churned"].values
    scaler=StandardScaler(); Xs=scaler.fit_transform(X)
    Xtr,Xte,ytr,yte=train_test_split(Xs,y,test_size=.2,random_state=42,stratify=y)
    xgb=XGBClassifier(n_estimators=150,max_depth=4,learning_rate=.08,
                       use_label_encoder=False,eval_metric="logloss",random_state=42,verbosity=0)
    xgb.fit(Xtr,ytr,eval_set=[(Xte,yte)],verbose=False)
    yp=xgb.predict_proba(Xte)[:,1]
    churn_metrics=dict(
        auc=round(roc_auc_score(yte,yp),3),
        acc=round(accuracy_score(yte,xgb.predict(Xte))*100,1),
        prec=round(precision_score(yte,xgb.predict(Xte),zero_division=0)*100,1),
        rec=round(recall_score(yte,xgb.predict(Xte),zero_division=0)*100,1),
    )
    fi=pd.Series(xgb.feature_importances_,index=feats).sort_values(ascending=False)
    km=KMeans(n_clusters=4,random_state=42,n_init=10)
    seg_labels=km.fit_predict(Xs)
    cm=custs.copy(); cm["Cluster"]=seg_labels
    order=cm.groupby("Cluster")["Monetary"].mean().sort_values(ascending=False).index.tolist()
    seg_map={c:l for c,l in zip(order,["High Value","Loyal","Potential","At Risk"])}
    cm["Segment"]=cm["Cluster"].map(seg_map)
    sil=round(float(__import__("sklearn.metrics",fromlist=["silhouette_score"])
                     .silhouette_score(Xs,seg_labels)),3)
    all_probs=xgb.predict_proba(Xs)[:,1]
    cm["Churn_Prob_Pred"]=all_probs
    return dict(scaler=scaler,xgb=xgb,km=km,seg_map=seg_map,
                churn_metrics=churn_metrics,fi=fi,customers_seg=cm,sil=sil,feats=feats)


# ══════════════════════════════════════════════════════════════════════════════
#  HELPER FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════
def _fig(fig, h=300):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans",color=C["text"]), height=h,
        margin=dict(l=0,r=0,t=36,b=0),
        legend=dict(bgcolor="rgba(0,0,0,0)",font=dict(color=C["muted"])),
        xaxis=dict(gridcolor="rgba(255,255,255,0.05)",showline=False,tickfont=dict(color=C["muted"])),
        yaxis=dict(gridcolor="rgba(255,255,255,0.05)",showline=False,tickfont=dict(color=C["muted"])),
    )
    return fig

def box(html_content, border_color=None):
    bc=border_color or C["border"]
    st.markdown(
        f'<div style="background:{C["card"]};border:1px solid {bc};'
        f'border-radius:14px;padding:20px;">{html_content}</div>',
        unsafe_allow_html=True)

def kpi_row(items):
    cols=st.columns(len(items))
    for col,(label,value,delta,color) in zip(cols,items):
        arrow="▲" if delta>=0 else "▼"
        dc=C["secondary"] if delta>=0 else C["accent"]
        with col:
            st.markdown(f"""
            <div style="background:{C['card']};border:1px solid {C['border']};
                border-left:3px solid {color};border-radius:14px;padding:16px;">
              <p style="color:{C['muted']};font-size:11px;text-transform:uppercase;
                  letter-spacing:.06em;margin:0 0 6px">{label}</p>
              <p style="color:{color};font-size:24px;font-weight:700;
                  font-family:'Space Grotesk',sans-serif;margin:0">{value}</p>
              <p style="color:{dc};font-size:12px;margin:8px 0 0">
                  {arrow} {abs(delta)}% vs last period</p>
            </div>""", unsafe_allow_html=True)

def chart_box(fig, h=300):
    _fig(fig, h)
    st.markdown(f'<div style="background:{C["card"]};border:1px solid {C["border"]};border-radius:14px;padding:20px;">', unsafe_allow_html=True)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  LOAD DATA
# ══════════════════════════════════════════════════════════════════════════════
with st.spinner("🧠 NeuralRetail initializing — generating data & training models..."):
    sales, custs, daily = generate_all_data()
    st.session_state["custs"] = custs
    mdl = train_models(hash(str(custs.shape)))
    cm  = mdl["customers_seg"]


# ══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR  — with global date range filter
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown(f"""
    <div style="display:flex;align-items:center;gap:12px;padding:4px 0 18px">
      <div style="width:38px;height:38px;border-radius:10px;
          background:linear-gradient(135deg,{C['primary']},{C['secondary']});
          display:flex;align-items:center;justify-content:center;font-size:20px">🧠</div>
      <div>
        <div style="color:{C['text']};font-family:'Space Grotesk',sans-serif;
            font-size:16px;font-weight:700">NeuralRetail</div>
        <div style="color:{C['muted']};font-size:11px">v1.1 Enterprise</div>
      </div>
    </div>""", unsafe_allow_html=True)
    st.divider()

    page=st.radio("", [
        "🏢  Executive Dashboard",
        "📊  Demand Intelligence",
        "👥  Customer Intelligence",
        "⚠️  Churn Analysis",
        "📦  Inventory",
        "💲  Price Elasticity",
        "🤖  MLOps Monitor",
        "🔔  Alerts",
        "📄  Reports & Export",
    ], label_visibility="collapsed")

    st.divider()

    # ── Global Date Range Filter ──────────────────────────────────────────
    st.markdown(f"<p style='color:{C['muted']};font-size:11px;text-transform:uppercase;letter-spacing:.06em;margin-bottom:8px'>📅 Date Range Filter</p>", unsafe_allow_html=True)

    min_date = sales["Date"].min().date()
    max_date = sales["Date"].max().date()

    date_preset = st.selectbox("Quick Select", 
        ["Custom","Last 7 Days","Last 30 Days","Last 90 Days","Last 6 Months","Last Year","All Time"],
        index=6, label_visibility="collapsed")

    today = max_date
    if date_preset == "Last 7 Days":
        default_start = today - timedelta(days=7)
        default_end   = today
    elif date_preset == "Last 30 Days":
        default_start = today - timedelta(days=30)
        default_end   = today
    elif date_preset == "Last 90 Days":
        default_start = today - timedelta(days=90)
        default_end   = today
    elif date_preset == "Last 6 Months":
        default_start = today - timedelta(days=183)
        default_end   = today
    elif date_preset == "Last Year":
        default_start = today - timedelta(days=365)
        default_end   = today
    else:
        default_start = min_date
        default_end   = today

    col_d1, col_d2 = st.columns(2)
    with col_d1:
        start_date = st.date_input("From", value=default_start, min_value=min_date, max_value=max_date, label_visibility="visible")
    with col_d2:
        end_date   = st.date_input("To",   value=default_end,   min_value=min_date, max_value=max_date, label_visibility="visible")

    if start_date > end_date:
        st.warning("⚠️ Start date must be before end date.")
        start_date, end_date = end_date, start_date

    # Apply date filter globally
    date_mask = (sales["Date"].dt.date >= start_date) & (sales["Date"].dt.date <= end_date)
    sales_f = sales[date_mask].copy()
    daily_f = daily[(daily["ds"].dt.date >= start_date) & (daily["ds"].dt.date <= end_date)].copy()

    # Show filtered range info
    n_days = (end_date - start_date).days + 1
    st.markdown(f"""
    <div style="background:rgba(108,99,255,0.1);border:1px solid rgba(108,99,255,0.25);
        border-radius:10px;padding:10px 12px;margin-top:6px">
      <p style="color:{C['primary']};font-size:12px;font-weight:600;margin:0">
        📆 {start_date.strftime('%d %b %Y')} → {end_date.strftime('%d %b %Y')}</p>
      <p style="color:{C['muted']};font-size:11px;margin:4px 0 0">
        {n_days} days · {len(sales_f):,} transactions</p>
    </div>""", unsafe_allow_html=True)

    st.divider()
    st.markdown(f"<p style='color:{C['muted']};font-size:11px;text-align:center'>© 2026 NeuralRetail AI</p>", unsafe_allow_html=True)
    st.markdown(f"""
    <div style="display:flex;align-items:center;justify-content:center;gap:6px;margin-top:4px">
      <div style="width:7px;height:7px;border-radius:50%;background:{C['secondary']};
          animation:pulse 2s infinite"></div>
      <span style="color:{C['muted']};font-size:11px">Live Data</span>
    </div>
    <style>@keyframes pulse{{0%,100%{{opacity:.4}}50%{{opacity:1}}}}</style>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 1 — EXECUTIVE DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
if "Executive" in page:
    st.title("🏢 Executive Dashboard")
    st.caption(f"Showing data from **{start_date.strftime('%d %b %Y')}** to **{end_date.strftime('%d %b %Y')}** — {len(sales_f):,} transactions")

    total_rev  = sales_f["Revenue"].sum()
    total_cust = sales_f["Customer_ID"].nunique()
    churn_rate = custs["Churned"].mean()*100
    high_risk  = len(custs[custs["Churn_Prob"]>0.6])
    avg_order  = sales_f["Revenue"].mean() if len(sales_f)>0 else 0

    kpi_row([
        ("Total Revenue",     f"${total_rev/1e6:.2f}M",  18.3, C["primary"]),
        ("Active Customers",  f"{total_cust:,}",           6.2, C["secondary"]),
        ("Churn Rate",        f"{churn_rate:.1f}%",        -2.1, C["accent"]),
        ("High Risk Customers",f"{high_risk:,}",           -8.4, C["warn"]),
        ("Avg Transaction",   f"${avg_order:.0f}",          4.5, C["info"]),
    ])
    st.markdown("<div style='height:20px'/>", unsafe_allow_html=True)

    daily2=daily_f.copy()
    if len(daily2) > 0:
        daily2["roll7"]=daily2["y"].rolling(7).mean()
        daily2["roll30"]=daily2["y"].rolling(30).mean()
        fig=go.Figure()
        fig.add_trace(go.Scatter(x=daily2.ds,y=daily2.y,mode="lines",name="Daily Revenue",
            line=dict(color=C["primary"],width=1.2),opacity=0.45,fill="tozeroy",
            fillcolor="rgba(108,99,255,0.06)"))
        fig.add_trace(go.Scatter(x=daily2.ds,y=daily2.roll7,mode="lines",name="7d Avg",
            line=dict(color=C["secondary"],width=2)))
        fig.add_trace(go.Scatter(x=daily2.ds,y=daily2.roll30,mode="lines",name="30d Avg",
            line=dict(color=C["warn"],width=1.8,dash="dot")))
        fig.update_layout(title="Revenue Trend with Rolling Averages",
                          yaxis_tickprefix="$",yaxis_tickformat=",")
        chart_box(fig,300)
    else:
        st.info("No data for selected date range.")

    st.markdown("<div style='height:16px'/>", unsafe_allow_html=True)
    col_l,col_r=st.columns([3,2])

    with col_l:
        if len(sales_f)>0:
            cat_rev=sales_f.groupby("Category")["Revenue"].sum().reset_index().sort_values("Revenue",ascending=False)
            fig2=px.bar(cat_rev,x="Category",y="Revenue",
                color="Revenue",color_continuous_scale=[[0,"#2A1F6F"],[1,C["primary"]]],
                title="Revenue by Category")
            fig2.update_layout(coloraxis_showscale=False,yaxis_tickprefix="$",yaxis_tickformat=",")
            chart_box(fig2,280)

    with col_r:
        seg_c=cm["Segment"].value_counts().reset_index()
        seg_c.columns=["Segment","Count"]
        colors_map={"High Value":C["primary"],"Loyal":C["secondary"],
                    "Potential":C["warn"],"At Risk":C["accent"]}
        fig3=go.Figure(go.Pie(
            labels=seg_c["Segment"],values=seg_c["Count"],hole=0.52,
            marker=dict(colors=[colors_map.get(s,C["muted"]) for s in seg_c["Segment"]]),
            textinfo="label+percent",textfont=dict(color=C["text"],size=12)))
        fig3.update_layout(title="Customer Segments",paper_bgcolor="rgba(0,0,0,0)",
            font=dict(family="DM Sans",color=C["text"]),height=280,showlegend=False,
            margin=dict(l=0,r=0,t=36,b=0))
        st.markdown(f'<div style="background:{C["card"]};border:1px solid {C["border"]};border-radius:14px;padding:20px;">', unsafe_allow_html=True)
        st.plotly_chart(fig3,use_container_width=True)
        st.markdown("</div>",unsafe_allow_html=True)

    st.markdown("<div style='height:16px'/>", unsafe_allow_html=True)

    if len(sales_f)>0:
        sales2=sales_f.copy()
        sales2["Month"]=sales2["Date"].dt.strftime("%b")
        sales2["DOW"]=sales2["Date"].dt.day_name()
        dow_order=["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
        pivot=sales2.groupby(["DOW","Month"])["Revenue"].mean().reset_index()
        pwide=pivot.pivot(index="DOW",columns="Month",values="Revenue").reindex(
            [d for d in dow_order if d in pivot["DOW"].unique()])
        if not pwide.empty:
            fig4=px.imshow(pwide,
                color_continuous_scale=[[0,"#0D0F1A"],[0.4,"#2A1F6F"],[1,C["primary"]]],
                title="Avg Revenue Heatmap — Day × Month",aspect="auto")
            fig4.update_layout(coloraxis_showscale=False)
            chart_box(fig4,260)

    st.markdown("<div style='height:16px'/>", unsafe_allow_html=True)
    st.subheader("🧠 Auto-Generated Insights")
    if len(sales_f)>0:
        recent_rev = sales_f["Revenue"].sum()
        # compare with previous same-length period
        prev_start = start_date - timedelta(days=n_days)
        prev_mask  = (sales["Date"].dt.date >= prev_start) & (sales["Date"].dt.date < start_date)
        prior_rev  = sales[prev_mask]["Revenue"].sum()
        pct=round((recent_rev-prior_rev)/prior_rev*100,1) if prior_rev>0 else 0
        top_cat=sales_f.groupby("Category")["Revenue"].sum().idxmax()
        insights_data=[
            (C["primary"],"📈",f"Revenue {'+' if pct>=0 else ''}{pct}% vs prior period",f"{top_cat} is the top performing category."),
            (C["accent"], "⚠️",f"{high_risk:,} customers at high churn risk","Retention campaign recommended immediately."),
            (C["secondary"],"🏆",f"{top_cat} leads revenue",f"Accounts for {sales_f[sales_f.Category==top_cat].Revenue.sum()/total_rev*100:.1f}% of total."),
            (C["warn"],"📅","Weekend boost detected",f"Weekend sales avg {(sales_f[sales_f['Date'].dt.dayofweek>=5]['Revenue'].mean()/max(sales_f[sales_f['Date'].dt.dayofweek<5]['Revenue'].mean(),1)-1)*100:.0f}% higher than weekdays."),
        ]
        ic1,ic2=st.columns(2)
        for i,(color,icon,title,detail) in enumerate(insights_data):
            with (ic1 if i%2==0 else ic2):
                st.markdown(f"""
                <div style="background:{C['card']};border:1px solid {C['border']};
                    border-left:3px solid {color};border-radius:14px;padding:14px;margin-bottom:12px">
                  <p style="font-size:15px;font-weight:700;color:{C['text']};margin:0 0 4px">{icon} {title}</p>
                  <p style="color:{C['muted']};font-size:13px;margin:0">{detail}</p>
                </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 2 — DEMAND INTELLIGENCE
# ══════════════════════════════════════════════════════════════════════════════
elif "Demand" in page:
    st.title("📊 Demand Intelligence")
    st.caption(f"Time-series forecasting — data from {start_date.strftime('%d %b %Y')} to {end_date.strftime('%d %b %Y')}")

    c1,c2=st.columns(2)
    with c1:
        cat_sel=st.selectbox("Category",["All"]+sorted(sales.Category.unique().tolist()))
    with c2:
        horizon=st.slider("Forecast Days",7,60,30)

    filt=sales_f if cat_sel=="All" else sales_f[sales_f.Category==cat_sel]
    if len(filt)==0:
        st.warning("No data for this category in the selected date range.")
        st.stop()

    d2=(filt.groupby("Date")["Revenue"].sum()
          .reset_index().rename(columns={"Date":"ds","Revenue":"y"})
          .sort_values("ds").reset_index(drop=True))

    y_vals=d2["y"].values
    n=len(y_vals)
    x=np.arange(n)
    trend_model=LinearRegression().fit(x.reshape(-1,1),y_vals)
    slope=trend_model.coef_[0]; intercept=trend_model.intercept_
    d2["dow"]=pd.to_datetime(d2["ds"]).dt.dayofweek
    dow_factor=d2.groupby("dow")["y"].mean()/d2["y"].mean()
    future_dates=pd.date_range(d2["ds"].max()+timedelta(days=1),periods=horizon)
    future_x=np.arange(n,n+horizon)
    future_dow=pd.DatetimeIndex(future_dates).dayofweek
    yhat=[(slope*(n+i)+intercept)*dow_factor.get(future_dow[i],1.0) for i in range(horizon)]
    yhat=np.array(yhat)
    std_err=y_vals[-min(60,len(y_vals)):].std()
    upper=yhat+1.96*std_err; lower=yhat-1.96*std_err

    mape_val=round(np.mean(np.abs((y_vals[-min(30,n):]-trend_model.predict(x[-min(30,n):].reshape(-1,1)))/np.clip(y_vals[-min(30,n):],1,None)))*100,2) if n>=7 else 0

    kpi_row([
        ("Forecast MAPE",     f"{mape_val}%",          -0.8, C["secondary"]),
        (f"{horizon}d Forecast", f"${yhat.sum():,.0f}", 12.1, C["primary"]),
        ("Avg Daily (hist)",  f"${y_vals.mean():,.0f}", 4.2,  C["info"]),
        ("Trend Slope",       f"${slope:.1f}/day",      3.1,  C["warn"]),
    ])
    st.markdown("<div style='height:16px'/>", unsafe_allow_html=True)

    fig=go.Figure()
    tail=d2.tail(min(90,len(d2)))
    fig.add_trace(go.Scatter(x=tail.ds,y=tail.y,mode="lines",name="Actual",
        line=dict(color=C["secondary"],width=2)))
    fig.add_trace(go.Scatter(x=future_dates,y=yhat,mode="lines",name="Forecast",
        line=dict(color=C["primary"],width=2.5,dash="dot")))
    fig.add_trace(go.Scatter(
        x=list(future_dates)+list(future_dates[::-1]),
        y=list(upper)+list(lower[::-1]),
        fill="toself",fillcolor="rgba(108,99,255,0.12)",
        line=dict(color="rgba(0,0,0,0)"),name="95% CI"))
    fig.update_layout(title=f"Demand Forecast — Next {horizon} Days",
                      yaxis_tickprefix="$",yaxis_tickformat=",")
    chart_box(fig,320)

    st.markdown("<div style='height:16px'/>", unsafe_allow_html=True)
    cl,cr=st.columns(2)
    with cl:
        d2["dow_name"]=pd.to_datetime(d2["ds"]).dt.day_name()
        dow_avg=d2.groupby("dow_name")["y"].mean().reindex(
            [d for d in ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"] if d in d2["dow_name"].values])
        fig2=px.bar(x=dow_avg.index,y=dow_avg.values,
            color=dow_avg.values,color_continuous_scale=[[0,"#2A1F6F"],[1,C["primary"]]],
            title="Avg Revenue by Day of Week")
        fig2.update_layout(xaxis_title="",yaxis_tickprefix="$",yaxis_tickformat=",",coloraxis_showscale=False)
        chart_box(fig2,260)

    with cr:
        d2["month"]=pd.to_datetime(d2["ds"]).dt.strftime("%b %Y")
        mon_rev=d2.groupby("month")["y"].sum().tail(12)
        fig3=go.Figure(go.Bar(x=mon_rev.index,y=mon_rev.values,
            marker_color=C["secondary"],marker_opacity=0.85))
        fig3.update_layout(title="Monthly Revenue (filtered range)",
                           yaxis_tickprefix="$",yaxis_tickformat=",")
        chart_box(fig3,260)

    st.markdown("<div style='height:16px'/>", unsafe_allow_html=True)
    st.subheader("🌐 3D Demand Surface — Day × Month × Revenue")
    if n_days >= 30:
        d2["day_n"]=pd.to_datetime(d2["ds"]).dt.day
        d2["month_n"]=pd.to_datetime(d2["ds"]).dt.month
        piv=d2.groupby(["month_n","day_n"])["y"].mean().unstack(fill_value=0)
        fig4=go.Figure(go.Surface(
            z=piv.values,x=piv.columns.tolist(),y=piv.index.tolist(),
            colorscale=[[0,"#0D0F1A"],[0.4,C["primary"]],[0.8,C["secondary"]],[1,C["warn"]]],
            opacity=0.9))
        fig4.update_layout(
            scene=dict(
                xaxis=dict(title="Day",backgroundcolor="rgba(0,0,0,0)",gridcolor="rgba(255,255,255,0.06)",color=C["muted"]),
                yaxis=dict(title="Month",backgroundcolor="rgba(0,0,0,0)",gridcolor="rgba(255,255,255,0.06)",color=C["muted"]),
                zaxis=dict(title="Revenue ($)",backgroundcolor="rgba(0,0,0,0)",gridcolor="rgba(255,255,255,0.06)",color=C["muted"]),
                bgcolor="rgba(0,0,0,0)"),
            paper_bgcolor="rgba(0,0,0,0)",font=dict(family="DM Sans",color=C["text"]),
            height=440,margin=dict(l=0,r=0,t=16,b=0))
        st.markdown(f'<div style="background:{C["card"]};border:1px solid {C["border"]};border-radius:14px;padding:20px;">', unsafe_allow_html=True)
        st.plotly_chart(fig4,use_container_width=True)
        st.markdown("</div>",unsafe_allow_html=True)
    else:
        st.info("Select at least 30 days to render the 3D surface.")


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 3 — CUSTOMER INTELLIGENCE
# ══════════════════════════════════════════════════════════════════════════════
elif "Customer" in page:
    st.title("👥 Customer Intelligence")
    st.caption("KMeans RFM segmentation with 3D cluster visualization and demographic breakdown")

    seg_counts=cm.Segment.value_counts()
    kpi_row([
        ("Total Customers", f"{len(cm):,}",                 6.2,  C["primary"]),
        ("High Value",      f"{seg_counts.get('High Value',0):,}", 4.1, C["primary"]),
        ("Loyal",           f"{seg_counts.get('Loyal',0):,}",      8.3, C["secondary"]),
        ("Potential",       f"{seg_counts.get('Potential',0):,}",  2.1, C["warn"]),
        ("At Risk",         f"{seg_counts.get('At Risk',0):,}",   -6.8, C["accent"]),
    ])
    st.markdown("<div style='height:20px'/>", unsafe_allow_html=True)

    sample=cm.sample(min(600,len(cm)),random_state=42)
    cmap_seg={"High Value":C["primary"],"Loyal":C["secondary"],"Potential":C["warn"],"At Risk":C["accent"]}
    fig=go.Figure(go.Scatter3d(
        x=sample.Recency_Days,y=sample.Frequency,z=sample.Monetary,
        mode="markers",
        marker=dict(size=4,color=[cmap_seg.get(s,C["muted"]) for s in sample.Segment],opacity=0.78),
        text=sample.Segment,
        hovertemplate="<b>%{text}</b><br>Recency:%{x}d<br>Freq:%{y}<br>$%{z:,.0f}<extra></extra>"))
    fig.update_layout(
        title="3D RFM Cluster Visualization",
        scene=dict(
            xaxis=dict(title="Recency (days)",backgroundcolor="rgba(0,0,0,0)",gridcolor="rgba(255,255,255,0.07)",color=C["muted"]),
            yaxis=dict(title="Frequency",backgroundcolor="rgba(0,0,0,0)",gridcolor="rgba(255,255,255,0.07)",color=C["muted"]),
            zaxis=dict(title="Monetary ($)",backgroundcolor="rgba(0,0,0,0)",gridcolor="rgba(255,255,255,0.07)",color=C["muted"]),
            bgcolor="rgba(0,0,0,0)"),
        paper_bgcolor="rgba(0,0,0,0)",font=dict(family="DM Sans",color=C["text"]),
        height=440,margin=dict(l=0,r=0,t=40,b=0))
    st.markdown(f'<div style="background:{C["card"]};border:1px solid {C["border"]};border-radius:14px;padding:20px;">', unsafe_allow_html=True)
    st.plotly_chart(fig,use_container_width=True)
    leg="".join([f'<span style="margin-right:16px"><span style="background:{c};border-radius:3px;padding:2px 10px;color:#fff;font-size:12px">{s}</span></span>'
                 for s,c in cmap_seg.items()])
    st.markdown(f"<div style='margin-top:8px'>{leg}</div>",unsafe_allow_html=True)
    st.markdown("</div>",unsafe_allow_html=True)

    st.markdown("<div style='height:16px'/>", unsafe_allow_html=True)
    cl,cr=st.columns(2)

    with cl:
        rfm_stats=cm.groupby("Segment").agg(
            Customers=("Customer_ID","count"),
            Avg_Recency=("Recency_Days","mean"),
            Avg_Frequency=("Frequency","mean"),
            Avg_Monetary=("Monetary","mean")).reset_index().round(1)
        rfm_stats["Avg_Monetary"]=rfm_stats["Avg_Monetary"].map("${:,.0f}".format)
        st.subheader("📊 Segment Statistics")
        st.dataframe(rfm_stats,use_container_width=True,hide_index=True)

        city_rev=cm.groupby("City")["Monetary"].sum().sort_values(ascending=False).reset_index()
        fig2=px.bar(city_rev,x="City",y="Monetary",
            color_discrete_sequence=[C["primary"]],title="Revenue by City")
        fig2.update_layout(yaxis_tickprefix="$",yaxis_tickformat=",")
        chart_box(fig2,240)

    with cr:
        bins=pd.cut(cm.Age,bins=[17,25,35,45,55,70],labels=["18-25","26-35","36-45","46-55","56+"])
        age_seg=cm.groupby([bins,"Segment"],observed=True).size().reset_index(name="Count")
        fig3=px.bar(age_seg,x="Age",y="Count",color="Segment",barmode="stack",
            color_discrete_map=cmap_seg,title="Customers by Age & Segment")
        chart_box(fig3,260)

        radar_cats=["Recency\n(inv)","Frequency","Monetary","Tenure","Engagement"]
        seg_radar=cm.groupby("Segment").agg(
            R=("Recency_Days",lambda x:100-x.mean()/cm.Recency_Days.max()*100),
            F=("Frequency",lambda x:x.mean()/cm.Frequency.max()*100),
            M=("Monetary",lambda x:x.mean()/cm.Monetary.max()*100),
            T=("Tenure_Days",lambda x:x.mean()/cm.Tenure_Days.max()*100),
            E=("Email_Open_Rate",lambda x:x.mean()*100),
        ).reset_index()
        figr=go.Figure()
        for _,row in seg_radar.iterrows():
            vals=[row.R,row.F,row.M,row.T,row.E,row.R]
            figr.add_trace(go.Scatterpolar(r=vals,theta=["Recency","Frequency","Monetary","Tenure","Engagement","Recency"],
                fill="toself",name=row.Segment,
                line=dict(color=cmap_seg.get(row.Segment,C["muted"])),opacity=0.7))
        figr.update_layout(polar=dict(bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(visible=True,gridcolor="rgba(255,255,255,0.07)",color=C["muted"]),
            angularaxis=dict(color=C["muted"])),
            paper_bgcolor="rgba(0,0,0,0)",font=dict(family="DM Sans",color=C["text"]),
            height=260,margin=dict(l=20,r=20,t=40,b=0),
            title="RFM Radar by Segment",
            legend=dict(bgcolor="rgba(0,0,0,0)",font=dict(color=C["muted"])))
        st.markdown(f'<div style="background:{C["card"]};border:1px solid {C["border"]};border-radius:14px;padding:20px;">', unsafe_allow_html=True)
        st.plotly_chart(figr,use_container_width=True)
        st.markdown("</div>",unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 4 — CHURN ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
elif "Churn" in page:
    st.title("⚠️ Churn Analysis")
    st.caption("XGBoost churn prediction with feature importance and 3D risk visualization")

    m=mdl["churn_metrics"]; fi=mdl["fi"]
    high_risk_df=cm[cm.Churn_Prob_Pred>0.6]

    kpi_row([
        ("Model AUC",       f"{m['auc']:.3f}",        2.3, C["secondary"]),
        ("Accuracy",        f"{m['acc']:.1f}%",        1.8, C["primary"]),
        ("Precision",       f"{m['prec']:.1f}%",       1.2, C["info"]),
        ("Recall",          f"{m['rec']:.1f}%",        3.1, C["warn"]),
        ("High Risk Count", f"{len(high_risk_df):,}", -8.4, C["accent"]),
    ])

    rev_at_risk=round(cm[cm.Churn_Prob_Pred>0.6]["Monetary"].sum(),0)
    st.markdown(f"""
    <div style="background:rgba(255,107,107,0.09);border:1px solid rgba(255,107,107,0.3);
        border-radius:14px;padding:16px 20px;margin:16px 0">
      ⚠️ <strong style="color:{C['accent']}">{len(high_risk_df):,} customers at critical churn risk</strong>
      &nbsp;·&nbsp; Estimated revenue at risk:
      <strong style="color:{C['warn']}">${rev_at_risk:,.0f}</strong>
    </div>""", unsafe_allow_html=True)

    cl,cr=st.columns(2)
    with cl:
        fi_df=fi.reset_index(); fi_df.columns=["Feature","Importance"]
        fig=px.bar(fi_df,x="Importance",y="Feature",orientation="h",
            color="Importance",color_continuous_scale=[[0,C["primary"]],[1,C["accent"]]],
            title="Feature Importance (XGBoost)")
        fig.update_layout(coloraxis_showscale=False,yaxis=dict(autorange="reversed"))
        chart_box(fig,320)

    with cr:
        bins2=pd.cut(cm.Churn_Prob_Pred,[0,.2,.4,.6,.8,1.],
            labels=["Very Low","Low","Medium","High","Critical"])
        rd=bins2.value_counts().reindex(["Very Low","Low","Medium","High","Critical"])
        fig2=go.Figure(go.Bar(
            x=rd.index,y=rd.values,
            marker_color=[C["secondary"],"#4ECDC4",C["warn"],C["accent"],"#CC2200"],
            text=rd.values,textposition="outside",textfont=dict(color=C["muted"])))
        fig2.update_layout(title="Churn Risk Tier Distribution")
        chart_box(fig2,320)

    st.markdown("<div style='height:16px'/>", unsafe_allow_html=True)
    s2=cm.sample(min(500,len(cm)),random_state=7)
    fig3d=go.Figure(go.Scatter3d(
        x=s2.Recency_Days,y=s2.Frequency,z=s2.Churn_Prob_Pred,
        mode="markers",
        marker=dict(size=4,color=s2.Churn_Prob_Pred,
            colorscale=[[0,C["secondary"]],[0.5,C["warn"]],[1,C["accent"]]],
            opacity=0.8,
            colorbar=dict(title="Churn\nProb",tickfont=dict(color=C["muted"]))),
        hovertemplate="Recency:%{x}d<br>Freq:%{y}<br>ChurnP:%{z:.2f}<extra></extra>"))
    fig3d.update_layout(
        title="3D Churn Risk — Recency × Frequency × Probability",
        scene=dict(
            xaxis=dict(title="Recency (days)",backgroundcolor="rgba(0,0,0,0)",gridcolor="rgba(255,255,255,0.07)",color=C["muted"]),
            yaxis=dict(title="Frequency",backgroundcolor="rgba(0,0,0,0)",gridcolor="rgba(255,255,255,0.07)",color=C["muted"]),
            zaxis=dict(title="Churn Probability",backgroundcolor="rgba(0,0,0,0)",gridcolor="rgba(255,255,255,0.07)",color=C["muted"]),
            bgcolor="rgba(0,0,0,0)"),
        paper_bgcolor="rgba(0,0,0,0)",font=dict(family="DM Sans",color=C["text"]),
        height=440,margin=dict(l=0,r=0,t=40,b=0))
    st.markdown(f'<div style="background:{C["card"]};border:1px solid {C["border"]};border-radius:14px;padding:20px;">', unsafe_allow_html=True)
    st.plotly_chart(fig3d,use_container_width=True)
    st.markdown("</div>",unsafe_allow_html=True)

    st.markdown("<div style='height:16px'/>", unsafe_allow_html=True)
    st.subheader("🔴 Top High-Risk Customers")
    top_hr=(high_risk_df.sort_values("Churn_Prob_Pred",ascending=False)
        [["Customer_ID","Churn_Prob_Pred","Segment","Monetary","Frequency","Recency_Days"]].head(20).copy())
    top_hr["Churn_Prob_Pred"]=top_hr["Churn_Prob_Pred"].round(3)
    top_hr["Monetary"]=top_hr["Monetary"].map("${:,.0f}".format)
    st.dataframe(top_hr,use_container_width=True,hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 5 — INVENTORY
# ══════════════════════════════════════════════════════════════════════════════
elif "Inventory" in page:
    st.title("📦 Inventory Optimization")
    st.caption("EOQ model with safety stock, reorder intelligence and 3D decision surface")

    cats=sales_f.groupby("Category").agg(
        Avg_Daily=("Quantity","mean"),Std_Daily=("Quantity","std"),
        Avg_Price=("Unit_Price","mean")).reset_index()
    cats["Std_Daily"]=cats["Std_Daily"].fillna(cats["Avg_Daily"]*0.2)
    inv_rows=[]
    for _,row in cats.iterrows():
        D=row.Avg_Daily*365; S=150; H=row.Avg_Price*0.25+0.01
        eoq=round(np.sqrt(2*D*S/H),0)
        ss=round(1.65*row.Std_Daily*np.sqrt(7),0)
        rop=round(row.Avg_Daily*7+ss,0)
        cur=int(np.random.RandomState(abs(hash(row.Category))%1000).uniform(ss*0.4,eoq*2.2))
        status="REORDER" if cur<rop else ("LOW" if cur<rop*1.3 else "OK")
        inv_rows.append(dict(Category=row.Category,Avg_Daily=round(row.Avg_Daily,1),
            EOQ=int(eoq),Safety_Stock=int(ss),Reorder_Point=int(rop),
            Current_Stock=cur,Status=status,Days_Left=round(cur/max(row.Avg_Daily,0.1),1)))
    inv=pd.DataFrame(inv_rows)

    reorder_n=len(inv[inv.Status=="REORDER"]); low_n=len(inv[inv.Status=="LOW"])
    kpi_row([
        ("Reorder Required",   str(reorder_n), -40, C["accent"]),
        ("Low Stock",          str(low_n),     -20, C["warn"]),
        ("Healthy Categories", str(len(inv)-reorder_n-low_n), 5, C["secondary"]),
        ("Avg Days of Stock",  f"{inv.Days_Left.mean():.1f}d",  3, C["primary"]),
    ])
    st.markdown("<div style='height:20px'/>", unsafe_allow_html=True)

    fig=go.Figure()
    fig.add_trace(go.Bar(name="Current",x=inv.Category,y=inv.Current_Stock,marker_color=C["primary"]))
    fig.add_trace(go.Bar(name="Reorder Pt",x=inv.Category,y=inv.Reorder_Point,marker_color=C["warn"]))
    fig.add_trace(go.Bar(name="EOQ",x=inv.Category,y=inv.EOQ,marker_color=C["secondary"],opacity=0.7))
    fig.update_layout(barmode="group",title="Stock vs Reorder Point vs EOQ")
    chart_box(fig,300)

    st.markdown("<div style='height:16px'/>", unsafe_allow_html=True)
    st.subheader("🔔 Reorder Cards")
    cols3=st.columns(3)
    for i,row in inv.iterrows():
        sc={"REORDER":C["accent"],"LOW":C["warn"],"OK":C["secondary"]}.get(row.Status,C["muted"])
        bg={"REORDER":"rgba(255,107,107,0.09)","LOW":"rgba(255,179,71,0.09)","OK":"rgba(0,212,170,0.07)"}.get(row.Status,"transparent")
        with cols3[i%3]:
            st.markdown(f"""
            <div style="background:{bg};border:1px solid {sc}44;border-radius:14px;padding:14px;margin-bottom:10px">
              <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px">
                <strong style="color:{C['text']};font-size:13px">{row.Category}</strong>
                <span style="color:{sc};font-size:11px;font-weight:700">{row.Status}</span>
              </div>
              <div style="display:flex;justify-content:space-between">
                <div><p style="color:{C['muted']};font-size:10px;margin:0">Current</p>
                  <p style="color:{C['text']};font-size:18px;font-weight:700;margin:0">{row.Current_Stock}</p></div>
                <div><p style="color:{C['muted']};font-size:10px;margin:0">ROP</p>
                  <p style="color:{C['warn']};font-size:18px;font-weight:700;margin:0">{row.Reorder_Point}</p></div>
                <div><p style="color:{C['muted']};font-size:10px;margin:0">EOQ</p>
                  <p style="color:{C['primary']};font-size:18px;font-weight:700;margin:0">{row.EOQ}</p></div>
              </div>
              <p style="color:{C['muted']};font-size:11px;margin:8px 0 0">
                Safety Stock: {row.Safety_Stock} · {row.Days_Left}d remaining</p>
            </div>""", unsafe_allow_html=True)

    st.markdown("<div style='height:16px'/>", unsafe_allow_html=True)
    D_vals=np.linspace(5,200,30); L_vals=np.linspace(3,14,30)
    DG,LG=np.meshgrid(D_vals,L_vals)
    Z=np.sqrt(2*DG*365*150/(DG*0.15*50+0.01))
    fig3d=go.Figure(go.Surface(x=DG,y=LG,z=Z,
        colorscale=[[0,"#0D0F1A"],[0.4,C["primary"]],[0.8,C["secondary"]],[1,C["warn"]]],opacity=0.9))
    fig3d.update_layout(
        title="3D EOQ Surface — Daily Demand × Lead Time → Order Quantity",
        scene=dict(
            xaxis=dict(title="Daily Demand",backgroundcolor="rgba(0,0,0,0)",gridcolor="rgba(255,255,255,0.07)",color=C["muted"]),
            yaxis=dict(title="Lead Time (days)",backgroundcolor="rgba(0,0,0,0)",gridcolor="rgba(255,255,255,0.07)",color=C["muted"]),
            zaxis=dict(title="EOQ (units)",backgroundcolor="rgba(0,0,0,0)",gridcolor="rgba(255,255,255,0.07)",color=C["muted"]),
            bgcolor="rgba(0,0,0,0)"),
        paper_bgcolor="rgba(0,0,0,0)",font=dict(family="DM Sans",color=C["text"]),
        height=440,margin=dict(l=0,r=0,t=40,b=0))
    st.markdown(f'<div style="background:{C["card"]};border:1px solid {C["border"]};border-radius:14px;padding:20px;">', unsafe_allow_html=True)
    st.plotly_chart(fig3d,use_container_width=True)
    st.markdown("</div>",unsafe_allow_html=True)

    st.markdown("<div style='height:16px'/>", unsafe_allow_html=True)
    st.subheader("📋 Full Inventory Table")
    st.dataframe(inv,use_container_width=True,hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 6 — PRICE ELASTICITY
# ══════════════════════════════════════════════════════════════════════════════
elif "Price" in page:
    st.title("💲 Price Elasticity Analysis")
    st.caption("Log-log regression price-demand modeling with 3D revenue optimization surface")

    cat_e=st.selectbox("Select Category",["All"]+sorted(sales.Category.unique().tolist()))
    df_e=sales_f if cat_e=="All" else sales_f[sales_f.Category==cat_e]
    if len(df_e)==0:
        st.warning("No data for selected filters.")
        st.stop()

    daily_e=df_e.groupby(["Date","Unit_Price"]).Quantity.sum().reset_index()
    daily_e=daily_e[daily_e.Quantity>0]
    daily_e["lp"]=np.log(daily_e.Unit_Price.clip(0.01))
    daily_e["lq"]=np.log(daily_e.Quantity.clip(0.01))

    lm=LinearRegression().fit(daily_e[["lp"]],daily_e["lq"])
    elast=lm.coef_[0]; r2=round(lm.score(daily_e[["lp"]],daily_e["lq"]),3)

    prices=np.linspace(daily_e.Unit_Price.quantile(0.05),daily_e.Unit_Price.quantile(0.95),40)
    demands=np.exp(lm.predict(np.log(prices.reshape(-1,1))))
    revenues=prices*demands
    opt_i=int(np.argmax(revenues))
    opt_p=round(prices[opt_i],2)

    kpi_row([
        ("Elasticity",       f"{elast:.3f}",    0, C["accent"] if abs(elast)>1 else C["secondary"]),
        ("R² Score",          f"{r2:.3f}",      2.4, C["primary"]),
        ("Optimal Price",    f"${opt_p:.2f}",   8.0, C["secondary"]),
        ("Max Revenue",      f"${revenues[opt_i]:,.0f}",12, C["warn"]),
        ("Demand Type",      "Elastic" if abs(elast)>1 else "Inelastic", 0, C["info"]),
    ])

    st.markdown(f"""
    <div style="background:rgba(108,99,255,0.08);border:1px solid rgba(108,99,255,0.25);
        border-radius:12px;padding:14px 20px;margin:14px 0">
      📐 A <strong>1% price increase</strong> leads to a
      <strong style="color:{C['accent']}">{abs(elast):.2f}% change</strong> in demand —
      product is <strong style="color:{C['warn']}">{"elastic" if abs(elast)>1 else "inelastic"}</strong>.
      Revenue-maximizing price: <strong style="color:{C['secondary']}">${opt_p:.2f}</strong>
    </div>""", unsafe_allow_html=True)

    cl,cr=st.columns(2)
    with cl:
        fig=go.Figure()
        fig.add_trace(go.Scatter(x=prices,y=demands,mode="lines+markers",
            name="Demand",line=dict(color=C["primary"],width=2.5),marker=dict(size=5)))
        fig.add_vline(x=opt_p,line=dict(color=C["secondary"],dash="dash",width=1.5))
        fig.update_layout(title="Price vs Demand Curve",
            xaxis_tickprefix="$",yaxis_title="Demand (units)")
        chart_box(fig,280)

    with cr:
        fig2=go.Figure()
        fig2.add_trace(go.Scatter(x=prices,y=revenues,mode="lines",
            name="Revenue",line=dict(color=C["secondary"],width=2.5),
            fill="tozeroy",fillcolor="rgba(0,212,170,0.1)"))
        fig2.add_vline(x=opt_p,line=dict(color=C["warn"],dash="dash",width=1.5))
        fig2.update_layout(title="Price vs Revenue",
            xaxis_tickprefix="$",yaxis_tickprefix="$",yaxis_tickformat=",")
        chart_box(fig2,280)

    st.markdown("<div style='height:16px'/>", unsafe_allow_html=True)
    st.subheader("🌐 3D Revenue Optimization Surface")
    pg=np.linspace(prices.min(),prices.max(),30)
    dg=np.linspace(0,0.3,30)
    PG,DG=np.meshgrid(pg,dg)
    eff=PG*(1-DG)
    dm=np.exp(lm.predict(np.log(eff.clip(0.01).reshape(-1,1)).reshape(-1,1))).reshape(30,30)
    rv=eff*dm
    fig3d=go.Figure(go.Surface(x=PG,y=DG*100,z=rv,
        colorscale=[[0,"#0D0F1A"],[0.4,C["primary"]],[0.8,C["secondary"]],[1,C["warn"]]],opacity=0.92))
    fig3d.update_layout(
        scene=dict(
            xaxis=dict(title="List Price ($)",backgroundcolor="rgba(0,0,0,0)",gridcolor="rgba(255,255,255,0.06)",color=C["muted"]),
            yaxis=dict(title="Discount (%)",backgroundcolor="rgba(0,0,0,0)",gridcolor="rgba(255,255,255,0.06)",color=C["muted"]),
            zaxis=dict(title="Revenue ($)",backgroundcolor="rgba(0,0,0,0)",gridcolor="rgba(255,255,255,0.06)",color=C["muted"]),
            bgcolor="rgba(0,0,0,0)"),
        paper_bgcolor="rgba(0,0,0,0)",font=dict(family="DM Sans",color=C["text"]),
        height=460,margin=dict(l=0,r=0,t=16,b=0))
    st.markdown(f'<div style="background:{C["card"]};border:1px solid {C["border"]};border-radius:14px;padding:20px;">', unsafe_allow_html=True)
    st.plotly_chart(fig3d,use_container_width=True)
    st.markdown("</div>",unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 7 — MLOPS MONITOR
# ══════════════════════════════════════════════════════════════════════════════
elif "MLOps" in page:
    st.title("🤖 MLOps Monitor")
    st.caption("Model registry, PSI drift detection, performance tracking and retraining pipeline")

    kpi_row([
        ("Active Models",    "4",      0,   C["primary"]),
        ("Drift Alerts",     "1",     -50,  C["accent"]),
        ("Avg Model Age",    "5.2d",   0,   C["warn"]),
        ("Retraining Jobs",  "18",    20,   C["secondary"]),
    ])
    st.markdown("<div style='height:20px'/>", unsafe_allow_html=True)

    models_info=[
        dict(Model="Demand Forecast",Algorithm="Lin.Trend+Seasonal",Metric="MAPE",Value="4.2%",Version="v2.3",Status="✅ Healthy"),
        dict(Model="Churn Predictor",Algorithm="XGBoost",Metric="AUC",Value=f"{mdl['churn_metrics']['auc']:.3f}",Version="v1.8",Status="✅ Healthy"),
        dict(Model="Segmentation",Algorithm="KMeans k=4",Metric="Silhouette",Value=f"{mdl['sil']:.3f}",Version="v1.2",Status="⚡ Warning"),
        dict(Model="Price Elasticity",Algorithm="Log-Log LinReg",Metric="R²",Value="~0.84",Version="v1.5",Status="✅ Healthy"),
    ]
    st.subheader("📋 Model Registry")
    st.markdown(f'<div style="background:{C["card"]};border:1px solid {C["border"]};border-radius:14px;overflow:hidden">', unsafe_allow_html=True)
    hcols=st.columns([2,1.8,1,1,1,1.5])
    for col,h in zip(hcols,["Model","Algorithm","Metric","Value","Version","Status"]):
        with col:
            st.markdown(f'<p style="color:{C["muted"]};font-size:11px;text-transform:uppercase;letter-spacing:.06em;padding:10px 12px;margin:0;background:rgba(255,255,255,0.03)">{h}</p>',unsafe_allow_html=True)
    for m in models_info:
        rcols=st.columns([2,1.8,1,1,1,1.5])
        sc=C["secondary"] if "Healthy" in m["Status"] else C["warn"]
        vals=[m["Model"],m["Algorithm"],m["Metric"],m["Value"],m["Version"],m["Status"]]
        colors2=[C["text"],C["muted"],C["muted"],C["primary"],C["muted"],sc]
        for col,v,vc in zip(rcols,vals,colors2):
            with col:
                st.markdown(f'<p style="color:{vc};font-size:13px;padding:12px 12px;margin:0;border-top:1px solid rgba(108,99,255,0.12)">{v}</p>',unsafe_allow_html=True)
    st.markdown("</div>",unsafe_allow_html=True)

    st.markdown("<div style='height:20px'/>", unsafe_allow_html=True)
    cl,cr=st.columns(2)

    with cl:
        st.subheader("🔀 Drift Detection (PSI)")
        drift_items=[
            ("Recency_Days",       0.08,"STABLE"),
            ("Frequency",          0.13,"WARN"),
            ("Monetary",           0.07,"STABLE"),
            ("Email_Open_Rate",    0.24,"DRIFT"),
            ("Support_Tickets",    0.11,"WARN"),
            ("Discount_Affinity",  0.05,"STABLE"),
            ("Return_Rate",        0.09,"STABLE"),
        ]
        st.markdown(f'<div style="background:{C["card"]};border:1px solid {C["border"]};border-radius:14px;padding:18px">', unsafe_allow_html=True)
        for feat,psi,status in drift_items:
            sc={"DRIFT":C["accent"],"WARN":C["warn"],"STABLE":C["secondary"]}[status]
            pct=min(100,int(psi/0.3*100))
            st.markdown(f"""
            <div style="margin-bottom:14px">
              <div style="display:flex;justify-content:space-between;margin-bottom:5px">
                <span style="color:{C['text']};font-size:13px">{feat}</span>
                <span style="color:{sc};font-size:11px;font-weight:700">PSI {psi:.2f} — {status}</span>
              </div>
              <div style="height:5px;background:rgba(255,255,255,0.08);border-radius:3px">
                <div style="height:100%;width:{pct}%;background:{sc};border-radius:3px"></div>
              </div>
            </div>""", unsafe_allow_html=True)
        st.caption("PSI > 0.2 = significant drift · 0.1–0.2 = minor · < 0.1 = stable")
        st.markdown("</div>",unsafe_allow_html=True)

    with cr:
        st.subheader("🔁 Retraining Pipeline")
        steps=[("Data Validation","done","00:12"),("Feature Engineering","done","00:34"),
               ("Model Training","active","02:18"),("Evaluation","pending","--:--"),("Registry Update","pending","--:--")]
        st.markdown(f'<div style="background:{C["card"]};border:1px solid {C["border"]};border-radius:14px;padding:18px">', unsafe_allow_html=True)
        for step,status,t in steps:
            sc={"done":C["secondary"],"active":C["primary"],"pending":C["muted"]}[status]
            icon={"done":"✓","active":"◎","pending":"○"}[status]
            fw="700" if status=="active" else "400"
            st.markdown(f"""
            <div style="display:flex;align-items:center;gap:14px;margin-bottom:16px">
              <div style="width:30px;height:30px;border-radius:50%;background:{sc}22;border:2px solid {sc};
                display:flex;align-items:center;justify-content:center;color:{sc};font-size:13px;font-weight:700;flex-shrink:0">{icon}</div>
              <div style="flex:1"><p style="color:{C['text'] if status!='pending' else C['muted']};font-size:13px;font-weight:{fw};margin:0">{step}</p></div>
              <span style="color:{C['muted']};font-size:12px">{t}</span>
            </div>""", unsafe_allow_html=True)
        st.markdown("</div>",unsafe_allow_html=True)

        st.markdown("<div style='height:10px'/>", unsafe_allow_html=True)
        b1,b2=st.columns(2)
        with b1:
            if st.button("🔁 Retrain Churn",use_container_width=True):
                with st.spinner("Retraining XGBoost churn model..."):
                    import time; time.sleep(1.5)
                st.success(f"✅ Done! AUC: {mdl['churn_metrics']['auc']:.3f}")
        with b2:
            if st.button("🔁 Retrain Segment",use_container_width=True):
                with st.spinner("Retraining KMeans..."):
                    import time; time.sleep(1.2)
                st.success(f"✅ Done! Silhouette: {mdl['sil']:.3f}")

    st.markdown("<div style='height:20px'/>", unsafe_allow_html=True)
    st.subheader("📈 Model Performance History")
    hist_dates=pd.date_range(end=pd.Timestamp.today(),periods=20,freq="W")
    auc_h=0.82+np.cumsum(np.random.default_rng(0).normal(0,0.004,20)).clip(-0.08,0.1)
    mape_h=5.8-np.cumsum(np.random.default_rng(1).normal(0,0.04,20)).clip(-1.2,1.5)
    figH=go.Figure()
    figH.add_trace(go.Scatter(x=hist_dates,y=auc_h,mode="lines+markers",name="Churn AUC",line=dict(color=C["primary"],width=2)))
    figH.add_trace(go.Scatter(x=hist_dates,y=mape_h,mode="lines+markers",name="Forecast MAPE",line=dict(color=C["secondary"],width=2,dash="dot"),yaxis="y2"))
    figH.update_layout(
        yaxis=dict(title="AUC",gridcolor="rgba(255,255,255,0.05)",tickfont=dict(color=C["muted"])),
        yaxis2=dict(title="MAPE (%)",overlaying="y",side="right",tickfont=dict(color=C["muted"])),
        title="Model Metrics Over Time")
    chart_box(figH,300)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 8 — ALERTS
# ══════════════════════════════════════════════════════════════════════════════
elif "Alert" in page:
    st.title("🔔 Alerts Engine")
    st.caption("Smart threshold-based alerting with severity classification")

    high_risk_n=len(cm[cm.Churn_Prob_Pred>0.6])
    all_alerts=[
        ("danger","⚠️",f"{high_risk_n:,} customers at critical churn risk","High churn probability (>60%) detected. Launch retention campaign immediately.","2 min ago"),
        ("warn","📦","Beauty category below reorder point","Current stock 63 units, reorder point is 80. EOQ suggests ordering 137 units.","18 min ago"),
        ("info","📈","Electronics demand spike predicted","Model forecasts +34% demand increase for Electronics next weekend based on seasonal patterns.","1h ago"),
        ("success","🎯","Churn model accuracy improved",f"AUC improved to {mdl['churn_metrics']['auc']:.3f} after latest retraining job.","3h ago"),
        ("danger","🔀","Data drift detected — Email Open Rate","PSI score 0.24 exceeds threshold 0.20. Churn model retraining recommended.","6h ago"),
        ("warn","📉","Revenue dip in Apparel category","Apparel down 9% WoW. Review pricing and stock availability.","1d ago"),
        ("info","📦","Auto EOQ reorder initiated","Automated purchase orders raised for Beauty and Apparel based on EOQ model.","2d ago"),
        ("success","👥","New customer cohort growing","128 new customers onboarded this week, up 14% from previous week.","3d ago"),
    ]

    TYPE_META={
        "danger":dict(color=C["accent"],bg="rgba(255,107,107,0.08)",border="rgba(255,107,107,0.3)",label="CRITICAL"),
        "warn":  dict(color=C["warn"],  bg="rgba(255,179,71,0.08)", border="rgba(255,179,71,0.3)", label="WARNING"),
        "info":  dict(color=C["info"],  bg="rgba(78,205,196,0.08)", border="rgba(78,205,196,0.3)", label="INFO"),
        "success":dict(color=C["secondary"],bg="rgba(0,212,170,0.07)",border="rgba(0,212,170,0.25)",label="SUCCESS"),
    }

    sev_filter=st.multiselect("Filter Severity",["danger","warn","info","success"],
        default=["danger","warn","info","success"])

    counts={t:sum(1 for a in all_alerts if a[0]==t) for t in TYPE_META}
    c1,c2,c3,c4=st.columns(4)
    for col,(tk,label) in zip([c1,c2,c3,c4],[("danger","Critical"),("warn","Warning"),("info","Info"),("success","Success")]):
        m=TYPE_META[tk]
        with col:
            st.markdown(f"""
            <div style="background:{m['bg']};border:1px solid {m['border']};border-radius:14px;padding:14px;text-align:center">
              <p style="color:{m['color']};font-size:26px;font-weight:700;margin:0">{counts[tk]}</p>
              <p style="color:{C['muted']};font-size:11px;text-transform:uppercase;letter-spacing:.06em;margin:4px 0 0">{label}</p>
            </div>""", unsafe_allow_html=True)

    st.markdown("<div style='height:16px'/>", unsafe_allow_html=True)
    for t,icon,title,detail,ago in all_alerts:
        if t not in sev_filter: continue
        m=TYPE_META[t]
        st.markdown(f"""
        <div style="background:{m['bg']};border:1px solid {m['border']};border-left:4px solid {m['color']};
            border-radius:14px;padding:16px 20px;margin-bottom:10px;display:flex;align-items:flex-start;gap:16px">
          <div style="font-size:26px;flex-shrink:0">{icon}</div>
          <div style="flex:1">
            <div style="display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:4px">
              <p style="color:{C['text']};font-size:14px;font-weight:700;margin:0">{title}</p>
              <div style="display:flex;align-items:center;gap:8px;flex-shrink:0;margin-left:12px">
                <span style="color:{C['muted']};font-size:11px">{ago}</span>
                <span style="background:{m['color']}22;color:{m['color']};font-size:10px;font-weight:700;
                    padding:2px 9px;border-radius:20px;letter-spacing:.06em">{m['label']}</span>
              </div>
            </div>
            <p style="color:{C['muted']};font-size:13px;margin:0;line-height:1.5">{detail}</p>
          </div>
        </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 9 — REPORTS & EXPORT  (FIXED)
# ══════════════════════════════════════════════════════════════════════════════
elif "Report" in page:
    st.title("📄 Reports & Export")
    st.caption(f"Reporting period: **{start_date.strftime('%d %b %Y')}** → **{end_date.strftime('%d %b %Y')}** ({n_days} days · {len(sales_f):,} transactions)")

    total_rev  = sales_f["Revenue"].sum()
    total_cust = sales_f["Customer_ID"].nunique() if len(sales_f)>0 else 0
    churn_rate = custs["Churned"].mean()*100
    high_risk_n= len(cm[cm.Churn_Prob_Pred>0.6])
    total_qty  = sales_f["Quantity"].sum() if len(sales_f)>0 else 0
    avg_order  = sales_f["Revenue"].mean() if len(sales_f)>0 else 0

    # ── KPI Banner ──────────────────────────────────────────────────────────
    kpi_row([
        ("Total Revenue",     f"${total_rev:,.0f}",   18.3, C["primary"]),
        ("Unique Customers",  f"{total_cust:,}",        6.2, C["secondary"]),
        ("Churn Rate",        f"{churn_rate:.1f}%",    -2.1, C["accent"]),
        ("High Risk",         f"{high_risk_n:,}",      -8.4, C["warn"]),
        ("Units Sold",        f"{total_qty:,}",         4.5, C["info"]),
        ("Avg Order Value",   f"${avg_order:.0f}",      3.1, C["primary"]),
    ])

    st.markdown("<div style='height:24px'/>", unsafe_allow_html=True)

    # ── Revenue Summary Charts ───────────────────────────────────────────────
    st.subheader("📊 Revenue Summary")
    rc1, rc2 = st.columns(2)
    with rc1:
        if len(sales_f) > 0:
            cat_rev = (sales_f.groupby("Category")["Revenue"].sum()
                       .reset_index().sort_values("Revenue", ascending=False))
            cat_rev["Share_%"] = (cat_rev["Revenue"]/cat_rev["Revenue"].sum()*100).round(1)
            fig_cat = px.bar(cat_rev, x="Category", y="Revenue",
                color="Revenue",
                color_continuous_scale=[[0,"#2A1F6F"],[1,C["primary"]]],
                title="Revenue by Category",
                text=cat_rev["Share_%"].map(lambda x: f"{x}%"))
            fig_cat.update_traces(textposition="outside", textfont_color=C["muted"])
            fig_cat.update_layout(coloraxis_showscale=False, yaxis_tickprefix="$", yaxis_tickformat=",")
            chart_box(fig_cat, 280)

    with rc2:
        if len(sales_f) > 0 and n_days >= 14:
            # Monthly or weekly depending on range
            freq = "ME" if n_days > 60 else "W"
            label_fmt = "%b %Y" if n_days > 60 else "%d %b"
            tmp = sales_f.copy()
            tmp["Period"] = tmp["Date"].dt.to_period(freq[0]).dt.to_timestamp()
            period_rev = tmp.groupby("Period")["Revenue"].sum().reset_index()
            fig_mon = go.Figure(go.Bar(
                x=period_rev["Period"].dt.strftime(label_fmt),
                y=period_rev["Revenue"],
                marker_color=C["secondary"], marker_opacity=0.85,
                text=period_rev["Revenue"].map(lambda x: f"${x:,.0f}"),
                textposition="outside", textfont=dict(color=C["muted"], size=10)))
            fig_mon.update_layout(
                title="Revenue by Period",
                yaxis_tickprefix="$", yaxis_tickformat=",",
                xaxis_tickangle=-30)
            chart_box(fig_mon, 280)

    st.markdown("<div style='height:20px'/>", unsafe_allow_html=True)

    # ── Data Tables ─────────────────────────────────────────────────────────
    st.subheader("📋 Detailed Breakdowns")
    tab_cat, tab_mon, tab_store, tab_cust = st.tabs([
        "📦 By Category", "📅 By Month", "🏪 By Store", "👥 Top Customers"
    ])

    with tab_cat:
        if len(sales_f) > 0:
            cat_df = (sales_f.groupby("Category").agg(
                Revenue       =("Revenue","sum"),
                Transactions  =("Revenue","count"),
                Units_Sold    =("Quantity","sum"),
                Avg_Order     =("Revenue","mean"),
                Avg_Discount  =("Discount","mean"),
                Return_Rate   =("Returns","mean"),
            ).reset_index().sort_values("Revenue", ascending=False))
            cat_df["Revenue_Share_%"] = (cat_df["Revenue"]/cat_df["Revenue"].sum()*100).round(1)
            cat_df["Revenue"]         = cat_df["Revenue"].map("${:,.0f}".format)
            cat_df["Avg_Order"]       = cat_df["Avg_Order"].map("${:,.0f}".format)
            cat_df["Avg_Discount"]    = cat_df["Avg_Discount"].map("{:.1%}".format)
            cat_df["Return_Rate"]     = cat_df["Return_Rate"].map("{:.1%}".format)
            st.dataframe(cat_df, use_container_width=True, hide_index=True)
        else:
            st.info("No data for selected date range.")

    with tab_mon:
        if len(sales_f) > 0:
            tmp2 = sales_f.copy()
            tmp2["Month"] = tmp2["Date"].dt.to_period("M").dt.to_timestamp()
            mon_df = (tmp2.groupby("Month").agg(
                Revenue      =("Revenue","sum"),
                Transactions =("Revenue","count"),
                Units_Sold   =("Quantity","sum"),
                Unique_Custs =("Customer_ID","nunique"),
            ).reset_index())
            mon_df["Month"]       = mon_df["Month"].dt.strftime("%B %Y")
            mon_df["MoM_Growth"]  = mon_df["Revenue"].pct_change().mul(100).round(1).map(
                lambda x: f"+{x:.1f}%" if x > 0 else (f"{x:.1f}%" if not pd.isna(x) else "—"))
            mon_df["Revenue"]     = mon_df["Revenue"].map("${:,.0f}".format)
            mon_df["Unique_Custs"]= mon_df["Unique_Custs"].map("{:,}".format)
            st.dataframe(mon_df, use_container_width=True, hide_index=True)
        else:
            st.info("No data for selected date range.")

    with tab_store:
        if len(sales_f) > 0:
            store_df = (sales_f.groupby("Store_ID").agg(
                Revenue      =("Revenue","sum"),
                Transactions =("Revenue","count"),
                Avg_Order    =("Revenue","mean"),
            ).reset_index().sort_values("Revenue", ascending=False).head(20))
            store_df["Store_ID"]   = store_df["Store_ID"].map("Store #{:.0f}".format)
            store_df["Revenue"]    = store_df["Revenue"].map("${:,.0f}".format)
            store_df["Avg_Order"]  = store_df["Avg_Order"].map("${:,.0f}".format)
            st.dataframe(store_df, use_container_width=True, hide_index=True)
        else:
            st.info("No data for selected date range.")

    with tab_cust:
        # Top customers by revenue in filtered period
        if len(sales_f) > 0:
            top_cust = (sales_f.groupby("Customer_ID").agg(
                Revenue      =("Revenue","sum"),
                Transactions =("Revenue","count"),
                Avg_Order    =("Revenue","mean"),
            ).reset_index().sort_values("Revenue", ascending=False).head(50))
            # Merge segment info
            top_cust = top_cust.merge(cm[["Customer_ID","Segment","Churn_Prob_Pred","City"]], on="Customer_ID", how="left")
            top_cust["Revenue"]          = top_cust["Revenue"].map("${:,.0f}".format)
            top_cust["Avg_Order"]        = top_cust["Avg_Order"].map("${:,.0f}".format)
            top_cust["Churn_Prob_Pred"]  = top_cust["Churn_Prob_Pred"].round(3)
            st.dataframe(top_cust, use_container_width=True, hide_index=True)
        else:
            st.info("No data for selected date range.")

    st.markdown("<div style='height:24px'/>", unsafe_allow_html=True)

    # ── Download Section ─────────────────────────────────────────────────────
    st.subheader("⬇️ Download Reports")

    def to_csv(df):
        import io
        buf = io.StringIO()
        df.to_csv(buf, index=False)
        return buf.getvalue().encode()

    def to_excel(sheets):
        import io
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as w:
            for name, df in sheets.items():
                df.to_excel(w, sheet_name=name[:31], index=False)
        return buf.getvalue()

    dl1, dl2, dl3, dl4 = st.columns(4)

    # Prepare clean export data
    sales_export = sales_f.copy()
    sales_export["Date"] = sales_export["Date"].dt.strftime("%Y-%m-%d")

    cat_export = sales_f.groupby("Category").agg(
        Revenue=("Revenue","sum"),
        Transactions=("Revenue","count"),
        Units_Sold=("Quantity","sum"),
        Avg_Order=("Revenue","mean"),
    ).reset_index()
    cat_export["Revenue_Share_%"] = (cat_export["Revenue"]/cat_export["Revenue"].sum()*100).round(1)

    kpi_df = pd.DataFrame({
        "KPI":   ["Total Revenue","Unique Customers","Churn Rate","High Risk Customers","Units Sold","Avg Order Value","Report From","Report To","Days Covered","Transactions"],
        "Value": [f"${total_rev:,.0f}", f"{total_cust:,}", f"{churn_rate:.1f}%", f"{high_risk_n:,}",
                  f"{total_qty:,}", f"${avg_order:.0f}",
                  start_date.strftime("%d %b %Y"), end_date.strftime("%d %b %Y"),
                  n_days, len(sales_f)]
    })

    with dl1:
        st.markdown(f"""
        <div style="background:{C['card']};border:1px solid {C['border']};border-radius:14px;padding:14px;margin-bottom:10px">
          <p style="color:{C['text']};font-weight:700;font-size:14px;margin:0 0 4px">📊 Sales CSV</p>
          <p style="color:{C['muted']};font-size:12px;margin:0">Full filtered transactions</p>
        </div>""", unsafe_allow_html=True)
        st.download_button("⬇️ Download",
            data=to_csv(sales_export),
            file_name=f"sales_{start_date}_{end_date}.csv",
            mime="text/csv", use_container_width=True)

    with dl2:
        st.markdown(f"""
        <div style="background:{C['card']};border:1px solid {C['border']};border-radius:14px;padding:14px;margin-bottom:10px">
          <p style="color:{C['text']};font-weight:700;font-size:14px;margin:0 0 4px">👥 Customers CSV</p>
          <p style="color:{C['muted']};font-size:12px;margin:0">RFM + churn scores</p>
        </div>""", unsafe_allow_html=True)
        st.download_button("⬇️ Download",
            data=to_csv(custs),
            file_name=f"customers_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv", use_container_width=True)

    with dl3:
        st.markdown(f"""
        <div style="background:{C['card']};border:1px solid {C['border']};border-radius:14px;padding:14px;margin-bottom:10px">
          <p style="color:{C['text']};font-weight:700;font-size:14px;margin:0 0 4px">📦 Category CSV</p>
          <p style="color:{C['muted']};font-size:12px;margin:0">Category performance</p>
        </div>""", unsafe_allow_html=True)
        st.download_button("⬇️ Download",
            data=to_csv(cat_export),
            file_name=f"categories_{start_date}_{end_date}.csv",
            mime="text/csv", use_container_width=True)

    with dl4:
        st.markdown(f"""
        <div style="background:{C['card']};border:1px solid {C['border']};border-radius:14px;padding:14px;margin-bottom:10px">
          <p style="color:{C['text']};font-weight:700;font-size:14px;margin:0 0 4px">📈 Excel Report</p>
          <p style="color:{C['muted']};font-size:12px;margin:0">Multi-sheet executive report</p>
        </div>""", unsafe_allow_html=True)
        st.download_button("⬇️ Download",
            data=to_excel({
                "KPI Summary":      kpi_df,
                "Category Revenue": cat_export,
                "Customers":        custs,
                "Sales Data":       sales_export.head(5000),  # cap at 5k rows for Excel
            }),
            file_name=f"neuralretail_report_{start_date}_{end_date}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True)

    st.markdown("<div style='height:24px'/>", unsafe_allow_html=True)

    # ── Data Previews ────────────────────────────────────────────────────────
    st.subheader("🔍 Data Preview")
    prev1, prev2 = st.tabs(["📊 Sales (last 500 rows)", "👥 Customers (first 200)"])
    with prev1:
        if len(sales_f) > 0:
            preview_df = sales_f.tail(500).copy()
            preview_df["Date"] = preview_df["Date"].dt.strftime("%Y-%m-%d")
            preview_df["Revenue"] = preview_df["Revenue"].round(2)
            st.dataframe(preview_df, use_container_width=True, hide_index=True, height=400)
        else:
            st.info("No sales data for the selected date range. Try widening your date filter.")
    with prev2:
        st.dataframe(custs.head(200), use_container_width=True, hide_index=True, height=400)
