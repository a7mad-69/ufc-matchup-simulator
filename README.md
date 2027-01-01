# UFC Matchup Simulator

Win, loss and draw probabilities for any two UFC fighters.

**Live app:** https://YOUR-APP.streamlit.app

## Run locally

    pip install -r requirements.txt
    streamlit run app.py

## Notes

- Data: ufcstats.com via Greco1899/scrape_ufc_stats.
- Test accuracy is about 63%.
- Cross-weight results use a manual size adjustment, not learned from data.
- Not affiliated with the UFC. Not betting advice.
