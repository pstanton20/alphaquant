import streamlit as st
import random
import requests
import yfinance as yf
import pandas as pd

# --- SYSTEM DASHBOARD CONFIGURATION ---
st.set_page_config(page_title="AlphaQuant Core Elite", page_icon="⚡", layout="wide")
st.title("⚡ AlphaQuant Elite: Live Data Pipeline & Local AI Engine")
st.write("---")

# --- NAVIGATION SIDEBAR ---
mode = st.sidebar.radio(
    "Select System Engine",
    ["🏀 Live Sports Analytics", "📈 Live Market Predictor", "🤖 Local AI Chat"]
)

# ==========================================================
# ADVANCED PIPELINE: LIVE NBA STATS SCRAPER
# ==========================================================
@st.cache_data(ttl=14400) # Caches scraped site data for 4 hours to avoid rate limiting
def scrape_nba_team_stats():
    """Scrapes historical team offensive and defensive scoring metrics from the web."""
    try:
        # Pull Offensive PPG
        off_url = "https://teamrankings.com"
        off_tables = pd.read_html(off_url)
        df_off = off_tables[['Team', '2025']] # Reads newest available active column
        df_off.columns = ['Team', 'PPG']

        # Pull Defensive Points Allowed
        def_url = "https://teamrankings.com"
        def_tables = pd.read_html(def_url)
        df_def = def_tables[['Team', '2025']]
        df_def.columns = ['Team', 'OPPG']

        # Merge Scraped Tables into a Uniform Dataset
        stats_df = pd.merge(df_off, df_def, on='Team')

        # Standardize site naming variants to align with bookmaker APIs
        name_mapping = {
            "LA Clippers": "Los Angeles Clippers", "LA Lakers": "Los Angeles Lakers",
            "NY Knicks": "New York Knicks", "Gold State": "Golden State Warriors",
            "Oklahoma City": "Oklahoma City Thunder", "Utah": "Utah Jazz",
            "Boston": "Boston Celtics", "Miami": "Miami Heat", "Milwaukee": "Milwaukee Bucks",
            "Philadelphia": "Philadelphia 76ers", "Brooklyn": "Brooklyn Nets",
            "Cleveland": "Cleveland Cavaliers", "Indiana": "Indiana Pacers",
            "Orlando": "Orlando Magic", "Chicago": "Chicago Bulls", "Atlanta": "Atlanta Hawks",
            "Toronto": "Toronto Raptors", "Charlotte": "Charlotte Hornets",
            "Washington": "Washington Wizards", "Denver": "Denver Nuggets",
            "Minnesota": "Minnesota Timberwolves", "Phoenix": "Phoenix Suns",
            "Sacramento": "Sacramento Kings", "Dallas": "Dallas Mavericks",
            "New Orleans": "New Orleans Pelicans", "Houston": "Houston Rockets",
            "Memphis": "Memphis Grizzlies", "San Antonio": "San Antonio Spurs",
            "Portland": "Portland Trail Blazers", "Detroit": "Detroit Pistons"
        }
        stats_df['Team'] = stats_df['Team'].map(name_mapping).fillna(stats_df['Team'])
        return stats_df
    except Exception as e:
        st.error(f"⚠️ Scraping pipeline failure: {e}")
        return None

# ----------------------------------------------------------
# MODULE 1: WEB-POWERED SPORTS SIMULATOR
# ----------------------------------------------------------
if mode == "🏀 Live Sports Analytics":
    st.header("🏀 Web-Scraped Matchup Simulator")
    st.write("Fetches real-time upcoming matchups and feeds actual season stats")

    # Input for The Odds API Key (Free tier at https://the-odds-api.com)
    API_KEY = st.text_input("Enter 'The Odds API' Key", type="password")

    if API_KEY:
        # Execute background scraper pipeline
        with st.spinner("Scraping live team analytics tables..."):
            team_database = scrape_nba_team_stats()

        if team_database is not None:
            try:
                with st.spinner("Fetching active bookmaker spreads..."):
                    url = f"https://the-odds-api.com{API_KEY}&regions=us&markets=spreads"
                    response = requests.get(url).json()

                if isinstance(response, dict) and "error" in response:
                    st.error(f"API Connection Error: {response.get('error')}")
                elif not response:
                    st.warning("No active upcoming games found in database right now.")
                else:
                    game_options = {f"{g['home_team']} vs {g['away_team']}": g for g in response}
                    selected_game = st.selectbox("Select Active Matchup", list(game_options.keys()))

                    game_data = game_options[selected_game]
                    home_team = game_data['home_team']
                    away_team = game_data['away_team']

                    # Safely isolate live line spreads
                    spread = 0.0
                    try:
                        bookmakers = game_data.get('bookmakers', [])
                        if bookmakers:
                            markets = bookmakers.get('markets', [])
                            if markets:
                                outcomes = markets.get('outcomes', [])
                                for outcome in outcomes:
                                    if outcome.get('name') == home_team:
                                        spread = outcome.get('point', 0.0)
                    except (KeyError, IndexError):
                        pass

                    st.info(f"🏀 Live Bookmaker Line Found: {home_team} Spread is {spread}")

                    # Query data matrices for matched variables
                    home_stats = team_database[team_database['Team'].str.contains(home_team, case=False, na=False)]
                    away_stats = team_database[team_database['Team'].str.contains(away_team, case=False, na=False)]

                    if not home_stats.empty and not away_stats.empty:
                        # Extract the exact statistical metrics from the web scraper
                        home_ppg = float(home_stats['PPG'].values)
                        home_oppg = float(home_stats['OPPG'].values)
                        away_ppg = float(away_stats['PPG'].values)
                        away_oppg = float(away_stats['OPPG'].values)

                        st.success(f"📊 Matched Data! {home_team} (Off: {home_ppg}, Def: {home_oppg}) vs {away_team} (Off: {away_ppg}, Def: {away_oppg})")
                        sim_count = st.number_input("Number of Simulations", 100, 100000, 10000, step=100)

                        if st.button("🏈 Calculate Win Edge"):
                            wins_home, wins_away = 0, 0

                            # Mathematical model baseline projection using real data
                            base_home_score = (home_ppg + away_oppg) / 2
                            base_away_score = (away_ppg + home_oppg) / 2

                            # Execute algorithmic cycles completely offline
                            for _ in range(sim_count):
                                score_home = round(random.gauss(base_home_score, 10))
                                score_away = round(random.gauss(base_away_score, 10))

                                if score_home == score_away:
                                    score_home += 1 if random.random() > 0.5 else -1

                                if score_home > score_away:
                                    wins_home += 1
                                else:
                                    wins_away += 1

                            pct_home = (wins_home / sim_count) * 100
                            pct_away = (wins_away / sim_count) * 100

                            st.subheader("⚙️ Algorithmic Output")
                            col1, col2 = st.columns(2)
                            with col1:
                                st.metric(f"{home_team} Win Probability", f"{pct_home:.2f}%")
                            with col2:
                                st.metric(f"{away_team} Win Probability", f"{pct_away:.2f}%")
                    else:
                        st.warning("⚠️ App fetched live game, but team names could not be matched in database.")
            except Exception as e:
                st.error(f"Network interface issue: {e}")
    else:
        st.info("💡 Paste your free API key from 'The Odds API' above to populate matchups.")

# ----------------------------------------------------------
# MODULE 2: LIVE STOCK PREDICTOR (YAHOO FINANCE)
# ----------------------------------------------------------
elif mode == "📈 Live Market Predictor":
    st.header("📈 Live Financial Asset Forecaster")
    st.write("Streams live market endpoints via Yahoo Finance to run future portfolio scenarios")

    ticker_symbol = st.text_input("Enter Stock Ticker Symbol", "NVDA").upper()
    timeline_years = st.slider("Forecast Timeline (Years)", 1, 30, 10)
    monthly_buy = st.number_input("Monthly Capital Addition ($)", 0, 10000, 250, step=50)

    if st.button("📈 Fetch & Compute Trajectory"):
        with st.spinner(f"Pulling live metrics for {ticker_symbol}..."):
            try:
                asset = yf.Ticker(ticker_symbol)
                history = asset.history(period="1y")

                if history.empty:
                    st.error("Invalid ticker or data unavailable. Please verify symbol.")
                else:
                    live_price = history['Close'].iloc[-1]
                    st.metric(f"Current Live {ticker_symbol} Market Valuation", f"${live_price:.2f}")

                    total_months = timeline_years * 12
                    estimated_annual_growth = 0.12 # Benchmark S&P index baseline
                    monthly_rate = (1 + estimated_annual_growth) ** (1/12) - 1

                    portfolio_track = []
                    current_value = live_price

                    for _ in range(total_months):
                        current_value = (current_value + monthly_buy) * (1 + monthly_rate)
                        portfolio_track.append(current_value)

                    st.success(f"💰 Projected Portfolio Balance: ${current_value:,.2f}")
                    st.line_chart(portfolio_track)
