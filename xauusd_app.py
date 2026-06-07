import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import requests
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(page_title="XAUUSD Analyzer", page_icon="🥇", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Rajdhani:wght@400;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Rajdhani', sans-serif; }
.stApp { background: linear-gradient(135deg, #0a0e1a 0%, #0f1628 100%); }
h1,h2,h3,h4 { color:#f0c040 !important; letter-spacing:2px; }

.big-signal {
    text-align: center;
    padding: 28px 20px;
    border-radius: 14px;
    margin: 10px 0 20px 0;
}
.big-signal .sig-word {
    font-family: 'Rajdhani', sans-serif;
    font-size: 3.5rem;
    font-weight: 700;
    letter-spacing: 6px;
}
.big-signal .sig-sub {
    font-size: 1rem;
    color: #cbd5e1;
    letter-spacing: 2px;
    margin-top: 6px;
}
.sig-buy  { background: linear-gradient(135deg,#052e16,#14532d); border: 2px solid #22c55e; }
.sig-sell { background: linear-gradient(135deg,#2d0a0a,#7f1d1d); border: 2px solid #ef4444; }
.sig-neutral { background: linear-gradient(135deg,#1c1a05,#3d3600); border: 2px solid #eab308; }

.level-box {
    background: #111827;
    border-radius: 10px;
    padding: 14px 18px;
    margin: 7px 0;
    border-left: 4px solid;
}
div[data-testid="metric-container"] {
    background:#111827; border:1px solid #f0c04033;
    border-radius:6px; padding:10px;
}
div[data-testid="metric-container"] label { color:#94a3b8 !important; }
div[data-testid="metric-container"] div[data-testid="stMetricValue"] {
    color:#f0c040 !important; font-family:'Share Tech Mono',monospace;
}
</style>
""", unsafe_allow_html=True)


# ── Data ──────────────────────────────────────────────────────────────────────
@st.cache_data(ttl=180, show_spinner=False)
def fetch_data(timeframe):
    days = {"15m": 5, "1h": 20, "4h": 60}[timeframe]
    try:
        import yfinance as yf
        end = datetime.now()
        start = end - timedelta(days=days)
        df = yf.download("GC=F", start=start, end=end, interval=timeframe,
                         progress=False, auto_adjust=True, timeout=12)
        if df.empty:
            df = yf.download("GLD", start=start, end=end, interval=timeframe,
                             progress=False, auto_adjust=True, timeout=12)
        df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
        df = df[['Open','High','Low','Close']].dropna()
        if len(df) > 30:
            return df.tail(300)
    except Exception:
        pass
    return pd.DataFrame()


# ── Indicators ────────────────────────────────────────────────────────────────
def add_indicators(df):
    c = df['Close'].squeeze()
    d = c.diff()
    g = d.where(d>0,0).rolling(14).mean()
    l = (-d.where(d<0,0)).rolling(14).mean()
    df['RSI'] = 100-(100/(1+g/l))

    e12 = c.ewm(span=12,adjust=False).mean()
    e26 = c.ewm(span=26,adjust=False).mean()
    df['MACD'] = e12-e26
    df['MACD_Signal'] = df['MACD'].ewm(span=9,adjust=False).mean()
    df['MACD_Hist']   = df['MACD']-df['MACD_Signal']

    sma = c.rolling(20).mean()
    std = c.rolling(20).std()
    df['BB_Upper'] = sma+2*std
    df['BB_Lower'] = sma-2*std

    df['EMA20']  = c.ewm(span=20, adjust=False).mean()
    df['EMA50']  = c.ewm(span=50, adjust=False).mean()
    df['EMA200'] = c.ewm(span=200,adjust=False).mean()

    tr = pd.concat([df['High']-df['Low'],
                    (df['High']-c.shift()).abs(),
                    (df['Low'] -c.shift()).abs()], axis=1).max(axis=1)
    df['ATR'] = tr.rolling(14).mean()

    lo = df['Low'].rolling(14).min()
    hi = df['High'].rolling(14).max()
    df['StochK'] = 100*(c-lo)/(hi-lo)
    df['StochD'] = df['StochK'].rolling(3).mean()
    return df.dropna()


def sup_res(df, n=60):
    r = df.tail(n)
    ph, pl = [], []
    H, L = r['High'].values, r['Low'].values
    for i in range(2, len(H)-2):
        if H[i]>H[i-1] and H[i]>H[i-2] and H[i]>H[i+1] and H[i]>H[i+2]: ph.append(H[i])
        if L[i]<L[i-1] and L[i]<L[i-2] and L[i]<L[i+1] and L[i]<L[i+2]: pl.append(L[i])
    res = round(np.mean(sorted(ph)[-3:]),2) if len(ph)>=3 else round(r['High'].max(),2)
    sup = round(np.mean(sorted(pl)[:3]),2)  if len(pl)>=3 else round(r['Low'].min(),2)
    return sup, res


def get_signal(df, rsi_ob=70, rsi_os=30):
    lat, prv = df.iloc[-1], df.iloc[-2]
    score, reasons = 0, []

    rsi = float(lat['RSI'])
    if rsi < rsi_os:
        score+=2; reasons.append(f"🟢 RSI {rsi:.1f} — Oversold → BUY pressure")
    elif rsi > rsi_ob:
        score-=2; reasons.append(f"🔴 RSI {rsi:.1f} — Overbought → SELL pressure")
    else:
        reasons.append(f"⚪ RSI {rsi:.1f} — Neutral zone")

    if float(lat['MACD'])>float(lat['MACD_Signal']) and float(prv['MACD'])<=float(prv['MACD_Signal']):
        score+=3; reasons.append("🟢 MACD bullish crossover → Strong BUY")
    elif float(lat['MACD'])<float(lat['MACD_Signal']) and float(prv['MACD'])>=float(prv['MACD_Signal']):
        score-=3; reasons.append("🔴 MACD bearish crossover → Strong SELL")
    elif float(lat['MACD'])>float(lat['MACD_Signal']):
        score+=1; reasons.append("🟢 MACD above signal → Bullish momentum")
    else:
        score-=1; reasons.append("🔴 MACD below signal → Bearish momentum")

    if float(lat['EMA20'])>float(lat['EMA50']) and float(lat['Close'])>float(lat['EMA20']):
        score+=2; reasons.append("🟢 Price above EMA20 > EMA50 → Uptrend confirmed")
    elif float(lat['EMA20'])<float(lat['EMA50']) and float(lat['Close'])<float(lat['EMA20']):
        score-=2; reasons.append("🔴 Price below EMA20 < EMA50 → Downtrend confirmed")
    else:
        reasons.append("⚪ EMAs mixed — No clear trend")

    if float(lat['Close'])<float(lat['BB_Lower']):
        score+=1; reasons.append("🟢 Price below Lower BB → Mean reversion up likely")
    elif float(lat['Close'])>float(lat['BB_Upper']):
        score-=1; reasons.append("🔴 Price above Upper BB → Mean reversion down likely")

    sk = float(lat['StochK']); sd = float(lat['StochD'])
    if sk<20 and sk>sd:
        score+=1; reasons.append(f"🟢 Stochastic oversold crossover ({sk:.1f}) → BUY")
    elif sk>80 and sk<sd:
        score-=1; reasons.append(f"🔴 Stochastic overbought crossover ({sk:.1f}) → SELL")

    if   score >= 4: return "BUY",  "sig-buy",     "#22c55e", score, reasons
    elif score <= -4: return "SELL", "sig-sell",    "#ef4444", score, reasons
    elif score >= 2: return "WEAK BUY",  "sig-buy",  "#4ade80", score, reasons
    elif score <= -2: return "WEAK SELL","sig-sell", "#f87171", score, reasons
    else:            return "NEUTRAL",   "sig-neutral","#eab308",score, reasons


def calc_levels(df, signal, atr_mult=1.5, rr=2.0):
    lat   = df.iloc[-1]
    entry = round(float(lat['Close']),2)
    atr   = round(float(lat['ATR']),2)
    sup, res = sup_res(df)
    sl_dist = atr * atr_mult

    is_buy = "BUY" in signal
    if is_buy:
        sl  = round(min(entry - sl_dist, sup - atr*0.3), 2)
        tp1 = round(entry + abs(entry-sl)*rr, 2)
        tp2 = round(entry + abs(entry-sl)*rr*1.6, 2)
        tp3 = round(res, 2)
    else:
        sl  = round(max(entry + sl_dist, res + atr*0.3), 2)
        tp1 = round(entry - abs(sl-entry)*rr, 2)
        tp2 = round(entry - abs(sl-entry)*rr*1.6, 2)
        tp3 = round(sup, 2)

    sl_pips  = round(abs(entry-sl),2)
    tp1_pips = round(abs(entry-tp1),2)
    rr_act   = round(tp1_pips/sl_pips,2) if sl_pips>0 else 0
    return dict(entry=entry,sl=sl,tp1=tp1,tp2=tp2,tp3=tp3,
                sl_pips=sl_pips,tp1_pips=tp1_pips,rr=rr_act,
                support=sup,resistance=res,atr=atr)


# ── Chart ─────────────────────────────────────────────────────────────────────
def build_chart(df, lv, signal, tf):
    tail = df.tail(120).copy()

    fig = make_subplots(rows=3,cols=1,shared_xaxes=True,
                        vertical_spacing=0.03,row_heights=[0.60,0.20,0.20],
                        subplot_titles=(f"XAUUSD  {tf.upper()}","RSI (14)","MACD"))

    # Candlestick — NO fillcolor params (removed in newer plotly)
    fig.add_trace(go.Candlestick(
        x=tail.index,
        open=tail['Open'], high=tail['High'],
        low=tail['Low'],   close=tail['Close'],
        name="XAUUSD",
        increasing_line_color='#22c55e',
        decreasing_line_color='#ef4444'
    ), row=1, col=1)

    # EMAs
    for col,color,dash in [('EMA20','#f0c040','solid'),
                            ('EMA50','#60a5fa','dash'),
                            ('EMA200','#c084fc','dot')]:
        fig.add_trace(go.Scatter(x=tail.index,y=tail[col],name=col,
            line=dict(color=color,width=1.3,dash=dash),opacity=0.9), row=1,col=1)

    # Bollinger Bands
    fig.add_trace(go.Scatter(x=tail.index,y=tail['BB_Upper'],name='BB Upper',
        line=dict(color='#475569',width=0.8,dash='dot'),opacity=0.5), row=1,col=1)
    fig.add_trace(go.Scatter(x=tail.index,y=tail['BB_Lower'],name='BB Lower',
        line=dict(color='#475569',width=0.8,dash='dot'),
        fill='tonexty',fillcolor='rgba(71,85,105,0.05)',showlegend=False), row=1,col=1)

    # SL / TP / SR horizontal lines
    x0, x1 = tail.index[-40], tail.index[-1]
    lines = [
        (lv['entry'],    '#f0c040','ENTRY','solid'),
        (lv['sl'],       '#ef4444','SL',   'dash'),
        (lv['tp1'],      '#22c55e','TP1',  'dash'),
        (lv['tp2'],      '#86efac','TP2',  'dot'),
        (lv['support'],  '#60a5fa','SUP',  'dot'),
        (lv['resistance'],'#f97316','RES', 'dot'),
    ]
    for y,color,label,dash in lines:
        fig.add_shape(type='line',x0=x0,x1=x1,y0=y,y1=y,
                      line=dict(color=color,width=1.5,dash=dash),row=1,col=1)
        fig.add_annotation(x=x1,y=y,text=f" {label}: {y:.1f}",
                           showarrow=False,font=dict(color=color,size=10),
                           xanchor='left',row=1,col=1)

    # RSI
    fig.add_trace(go.Scatter(x=tail.index,y=tail['RSI'],name='RSI',
        line=dict(color='#f0c040',width=1.5)), row=2,col=1)
    for lvl,clr in [(70,'#ef444488'),(50,'#47556966'),(30,'#22c55e88')]:
        fig.add_hline(y=lvl,line=dict(color=clr,width=0.8,dash='dot'),row=2,col=1)

    # MACD
    colors=['#22c55e' if v>=0 else '#ef4444' for v in tail['MACD_Hist']]
    fig.add_trace(go.Bar(x=tail.index,y=tail['MACD_Hist'],
        marker_color=colors,opacity=0.6,name='Hist'), row=3,col=1)
    fig.add_trace(go.Scatter(x=tail.index,y=tail['MACD'],
        line=dict(color='#60a5fa',width=1.2),name='MACD'), row=3,col=1)
    fig.add_trace(go.Scatter(x=tail.index,y=tail['MACD_Signal'],
        line=dict(color='#f97316',width=1.2),name='Signal'), row=3,col=1)

    fig.update_layout(
        paper_bgcolor='#0a0e1a', plot_bgcolor='#0f1628',
        font=dict(color='#94a3b8',family='Rajdhani'),
        height=680,
        legend=dict(bgcolor='#111827',bordercolor='#1e2535',
                    borderwidth=1,font=dict(size=10)),
        xaxis_rangeslider_visible=False,
        margin=dict(l=10,r=100,t=35,b=10),
    )
    for i in range(1,4):
        fig.update_xaxes(gridcolor='#1e2535',row=i,col=1)
        fig.update_yaxes(gridcolor='#1e2535',row=i,col=1)
    return fig


# ── Main App ──────────────────────────────────────────────────────────────────
def main():
    st.markdown("""
    <div style='text-align:center;padding:10px 0 4px 0;'>
        <span style='font-size:2.2rem;font-family:Rajdhani;font-weight:700;
                     color:#f0c040;letter-spacing:5px;'>
            🥇 XAUUSD GOLD ANALYZER
        </span><br/>
        <span style='color:#64748b;font-size:0.8rem;letter-spacing:3px;'>
            LIVE SIGNALS · STOP LOSS · TAKE PROFIT · 15M / 1H / 4H
        </span>
    </div>
    """, unsafe_allow_html=True)

    # Sidebar
    with st.sidebar:
        st.markdown("### ⚙️ SETTINGS")
        timeframe = st.selectbox("📊 Timeframe", ["15m","1h","4h"], index=1,
            format_func=lambda x: {"15m":"15 Minutes","1h":"1 Hour","4h":"4 Hours"}[x])
        st.markdown("---")
        st.markdown("### 🎯 RISK MANAGEMENT")
        atr_mult = st.slider("ATR Multiplier (SL width)", 1.0, 3.0, 1.5, 0.1)
        rr_ratio = st.slider("Risk : Reward  (TP1)",      1.0, 5.0, 2.0, 0.1)
        rsi_ob   = st.slider("RSI Overbought level",      60,  80,  70,  1)
        rsi_os   = st.slider("RSI Oversold level",        20,  40,  30,  1)
        st.markdown("---")
        if st.button("🔄 Refresh Data", use_container_width=True):
            st.cache_data.clear()
            st.rerun()
        st.caption("⚠️ Educational only. Not financial advice.")

    # Load
    with st.spinner("📡 Fetching live XAUUSD data..."):
        df_raw = fetch_data(timeframe)

    if df_raw is None or df_raw.empty or len(df_raw) < 50:
        st.error("❌ Could not load data. Click **Refresh Data** in the sidebar.")
        return

    df = add_indicators(df_raw.copy())
    if len(df) < 30:
        st.warning("⚠️ Not enough candles. Try a different timeframe.")
        return

    signal, sig_class, sig_color, score, reasons = get_signal(df, rsi_ob, rsi_os)
    lv  = calc_levels(df, signal, atr_mult, rr_ratio)
    lat = df.iloc[-1]

    # ── BIG SIGNAL BANNER ────────────────────────────────────────────────────
    emoji = "🟢" if "BUY" in signal else ("🔴" if "SELL" in signal else "⚪")
    st.markdown(f"""
    <div class="big-signal {sig_class}">
        <div class="sig-word" style="color:{sig_color};">{emoji} {signal} {emoji}</div>
        <div class="sig-sub">
            Score: {score:+d} &nbsp;|&nbsp; Timeframe: {timeframe.upper()}
            &nbsp;|&nbsp; Updated: {datetime.now().strftime('%H:%M:%S')}
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── PRICE METRICS ────────────────────────────────────────────────────────
    c1,c2,c3,c4,c5 = st.columns(5)
    c1.metric("💰 Gold Price",   f"${lv['entry']:,.2f}")
    c2.metric("📈 ATR (14)",     f"${lv['atr']:.2f}")
    c3.metric("🛡️ Support",      f"${lv['support']:,.2f}")
    c4.metric("🚧 Resistance",   f"${lv['resistance']:,.2f}")
    c5.metric("📊 RSI",          f"{float(lat['RSI']):.1f}")

    st.markdown("<br/>", unsafe_allow_html=True)

    # ── LEVELS + REASONS ─────────────────────────────────────────────────────
    col_l, col_r = st.columns([1, 2])

    with col_l:
        st.markdown("#### 🎯 TRADE LEVELS")
        is_buy = "BUY" in signal

        def lbox(label, value, color, sub=""):
            st.markdown(f"""
            <div class="level-box" style="border-color:{color};">
                <div style="color:#94a3b8;font-size:0.78rem;letter-spacing:1px;">{label}</div>
                <div style="color:{color};font-family:'Share Tech Mono',monospace;
                            font-size:1.5rem;font-weight:700;">${value:,.2f}</div>
                {"<div style='color:#64748b;font-size:0.75rem;'>"+sub+"</div>" if sub else ""}
            </div>
            """, unsafe_allow_html=True)

        lbox("📍 ENTRY PRICE",   lv['entry'], '#f0c040')
        lbox("🛑 STOP LOSS",     lv['sl'],    '#ef4444', f"Distance: ${lv['sl_pips']:.2f}")
        lbox("✅ TAKE PROFIT 1", lv['tp1'],   '#22c55e', f"RR Ratio: {lv['rr']}:1")
        lbox("✅ TAKE PROFIT 2", lv['tp2'],   '#86efac', f"Extended target")
        lbox("🏆 TAKE PROFIT 3", lv['tp3'],   '#4ade80', f"Key level target")

    with col_r:
        st.markdown("#### 📡 SIGNAL ANALYSIS")
        for r in reasons:
            st.markdown(f"- {r}")

        st.markdown("---")
        st.markdown("#### 📊 INDICATOR SNAPSHOT")
        i1,i2,i3 = st.columns(3)
        i1.metric("RSI",     f"{float(lat['RSI']):.1f}")
        i1.metric("EMA 20",  f"{float(lat['EMA20']):.2f}")
        i2.metric("MACD",    f"{float(lat['MACD']):.3f}")
        i2.metric("EMA 50",  f"{float(lat['EMA50']):.2f}")
        i3.metric("Stoch %K",f"{float(lat['StochK']):.1f}")
        i3.metric("EMA 200", f"{float(lat['EMA200']):.2f}")

    # ── CHART ────────────────────────────────────────────────────────────────
    st.markdown("#### 📈 PRICE CHART")
    st.plotly_chart(build_chart(df, lv, signal, timeframe), use_container_width=True)

    # ── RAW DATA ─────────────────────────────────────────────────────────────
    with st.expander("📋 Recent Candle Data (last 15)"):
        disp = df[['Open','High','Low','Close','RSI','MACD','ATR','EMA20','EMA50']]\
               .tail(15).round(2)
        st.dataframe(disp, use_container_width=True)

    st.markdown("""
    <div style='text-align:center;color:#334155;font-size:0.72rem;
                padding:16px 0;border-top:1px solid #1e2535;margin-top:20px;'>
        XAUUSD Gold Analyzer · RSI · MACD · Bollinger · EMA · Stochastic · ATR<br/>
        ⚠️ Not financial advice. Always use proper risk management.
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
