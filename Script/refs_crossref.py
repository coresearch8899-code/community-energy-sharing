"""Verify candidate references against Crossref; writes results/refs_crossref.json."""
import json, time, urllib.parse, urllib.request
from common import RES

CANDIDATES = [
 "Wright Firth The nature of domestic electricity loads and effects of time averaging on statistics and on-site generation calculations Applied Energy 2007",
 "Luthander Widen Nilsson Palm Photovoltaic self-consumption in buildings: A review Applied Energy 2015",
 "Beck Kondziella Huard Bruckner Assessing the influence of the temporal resolution of electrical load and PV generation profiles on self-consumption and sizing of PV-battery systems Applied Energy 2016",
 "Cao Siren Impact of simulation time-resolution on the matching of PV production and household electric demand Applied Energy 2014",
 "Hoevenaars Crawford Implications of temporal resolution for modeling renewables-based power systems Renewable Energy 2012",
 "Parag Sovacool Electricity market design for the prosumer era Nature Energy 2016",
 "Tushar Saha Yuen Smith Poor Peer-to-peer trading in electricity networks: an overview IEEE Transactions on Smart Grid 2020",
 "Sousa Soares Pinson Moret Baroche Sorin Peer-to-peer and community-based markets: A comprehensive review Renewable and Sustainable Energy Reviews 2019",
 "Gjorgievski Cundeva Georghiou Social arrangements, technical designs and impacts of energy communities: A review Renewable Energy 2021",
 "Moret Pinson Energy collectives: a community and fairness based approach to future electricity markets IEEE Transactions on Power Systems 2019",
 "Long Wu Zhou Jenkins Peer-to-peer energy sharing through a two-stage aggregated battery control in a community Microgrid Applied Energy 2018",
 "Fina Auer Friedl Profitability of PV sharing in energy communities: Use cases for different settlement patterns Energy 2019",
 "Cielo Margiaria Lazzeroni Mariuzzo Repetto Renewable Energy Communities business models under the 2020 Italian regulation Journal of Cleaner Production 2021",
 "Barabino Fioriti Energy Communities: A review on trends, energy system modelling, business models, and optimisation objectives Sustainable Energy Grids and Networks 2023",
 "Ratnam Weller Kellett Murray Residential load and rooftop PV generation: an Australian distribution network dataset International Journal of Sustainable Energy 2017",
 "Wiese Schlecht Bunke Open Power System Data Frictionless data for electricity system modelling Applied Energy 2019",
 "Meinecke Sarajlic Drauz SimBench A Benchmark Dataset of Electric Power Systems to Compare Innovative Solutions Based on Power Flow Analysis Energies 2020",
 "Thurner Scheidler pandapower an open-source python tool for convenient modeling, analysis, and optimization of electric power systems IEEE Transactions on Power Systems 2018",
 "Huangfu Hall Parallelizing the dual revised simplex method Mathematical Programming Computation 2018",
 "Holmgren Hansen Mikofski pvlib python: a python package for modeling solar energy systems Journal of Open Source Software 2018",
 "Ineichen Perez A new airmass independent formulation for the Linke turbidity coefficient Solar Energy 2002",
 "Chen Guestrin XGBoost: A Scalable Tree Boosting System KDD 2016",
 "Cao Wang Li Zhou Li Li BRITS: Bidirectional Recurrent Imputation for Time Series NeurIPS 2018",
 "Che Purushotham Cho Sontag Liu Recurrent Neural Networks for Multivariate Time Series with Missing Values Scientific Reports 2018",
 "Murray Stankovic Stankovic An electrical load measurements dataset of United Kingdom households from a two-year longitudinal study Scientific Data 2017",
 "Wang Chen Hong Kang Review of smart meter data analytics: applications, methodologies, and challenges IEEE Transactions on Smart Grid 2019",
 "Peppanen Zhang Grijalva Reno Handling bad or missing smart meter data through advanced data imputation ISGT 2016",
 "Himeur Ghanem Alsalemi Bensaali Amira Artificial intelligence based anomaly detection of energy consumption in buildings: A review, current trends and new perspectives Applied Energy 2021",
 "Karniadakis Kevrekidis Lu Perdikaris Wang Yang Physics-informed machine learning Nature Reviews Physics 2021",
 "Mulenga Bollen Etherden A review of hosting capacity quantification methods for photovoltaics in low-voltage distribution grids International Journal of Electrical Power and Energy Systems 2020",
 "Tonkoski Lopes El-Fouly Coordinated active power curtailment of grid connected PV inverters for overvoltage prevention IEEE Transactions on Sustainable Energy 2011",
 "Baran Wu Network reconfiguration in distribution systems for loss reduction and load balancing IEEE Transactions on Power Delivery 1989",
 "Bertsimas Sim The price of robustness Operations Research 2004",
 "Siler-Evans Azevedo Morgan Marginal emissions factors for the U.S. electricity system Environmental Science and Technology 2012",
 "Roberts Bruce MacGill Impact of shared battery energy storage systems on photovoltaic self-consumption and electricity bills in apartment buildings Applied Energy 2019",
 "Chaianong Bangviwat Menke Breitschopf Eichhammer Customer economics of residential PV-battery systems in Thailand Renewable Energy 2020",
 "Milanese Vicino Optimal estimation theory for dynamic systems with set membership uncertainty: an overview Automatica 1991",
 "Weckx Driesen Optimal local reactive power control by PV inverters IEEE Transactions on Sustainable Energy 2016",
 "Hirth The market value of variable renewables Energy Economics 2013",
 "Schwefel? skip",
 "Abdelkader? skip",
 "Ruhnau Bannik Otten Schill Direct or indirect electrification? flexibility skip",
 "Kuznetsova? skip",
 "Rodriguez-Pajaron Hernandez Milanovic Probabilistic assessment of the impact of electric vehicles and nonlinear loads on power quality skip",
 "Zhou Wu Long Gu Performance evaluation of peer-to-peer energy sharing models Energy Procedia 2017",
 "Mengelkamp Garttner Rock Kessler Orsini Weinhardt Designing microgrid energy markets: A case study: The Brooklyn Microgrid Applied Energy 2018",
 "Lowitzsch Hoicka van Tulder Renewable energy communities under the 2019 European Clean Energy Package Governance model for the energy clusters of the future Renewable and Sustainable Energy Reviews 2020",
 "Bertsch Geldermann Lühn Fichtner What drives the profitability of household PV investments, self-consumption and self-sufficiency? Applied Energy 2017",
 "Widen Wackelgard Lund Options for improving the load matching capability of distributed photovoltaics: Methodology and application to high-latitude data Solar Energy 2009",
 "Salom Marszal Widen Candanedo Lindberg Analysis of load match and grid interaction indicators in net zero energy buildings with simulated and monitored data Applied Energy 2014",
 "Vigna Pernetti Pasut Lollini New domain for promoting energy efficiency: Energy Flexible Building Cluster Sustainable Cities and Society 2018",
 "Junker Azar Lopes Lindberg Characterizing the energy flexibility of buildings and districts Applied Energy 2018",
 "Lund Lindgren Mikkola Salpakari Review of energy system flexibility measures to enable high levels of variable renewable electricity Renewable and Sustainable Energy Reviews 2015",
 "Kong Dong Jia Hill Xu Zhang Short-term residential load forecasting based on LSTM recurrent neural network IEEE Transactions on Smart Grid 2019",
 "Weron? skip",
 "Kuenzel? skip",
 "Lopez? skip",
 "Haben Singleton Grindrod Analysis and clustering of residential customers energy behavioral demand using smart meter data IEEE Transactions on Smart Grid 2016",
 "Hong Pinson Fan Zareipour Troccoli Hyndman Probabilistic energy forecasting: Global Energy Forecasting Competition 2014 and beyond International Journal of Forecasting 2016",
 "Kunsch The jackknife and the bootstrap for general stationary observations Annals of Statistics 1989",
 "Lahiri Resampling methods for dependent data Springer 2003",
 "Huber Robust estimation of a location parameter Annals of Mathematical Statistics 1964",
]


def query(q):
    url = "https://api.crossref.org/works?" + urllib.parse.urlencode({"query.bibliographic": q, "rows": 1})
    req = urllib.request.Request(url, headers={"User-Agent": "reference-checker/1.0 (python urllib)"})
    with urllib.request.urlopen(req, timeout=30) as r:
        it = json.load(r)["message"]["items"]
    if not it:
        return None
    i = it[0]
    return {"query": q, "doi": i.get("DOI"), "title": (i.get("title") or [""])[0],
            "authors": [f"{a.get('family','')}, {a.get('given','')}" for a in i.get("author", [])],
            "journal": (i.get("container-title") or [""])[0], "short_journal": (i.get("short-container-title") or [""])[0],
            "year": (i.get("issued", {}).get("date-parts") or [[None]])[0][0],
            "volume": i.get("volume"), "issue": i.get("issue"), "page": i.get("page"),
            "article_number": i.get("article-number"), "type": i.get("type"), "publisher": i.get("publisher"),
            "score": i.get("score")}


out = []
for q in CANDIDATES:
    if "skip" in q:
        continue
    try:
        r = query(q)
    except Exception as ex:
        r = {"query": q, "error": repr(ex)}
    out.append(r)
    print((r or {}).get("year"), "|", (r or {}).get("title", "")[:90], "|", (r or {}).get("journal", "")[:40], "|", (r or {}).get("doi"))
    time.sleep(0.4)
json.dump(out, open(RES / "refs_crossref.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
