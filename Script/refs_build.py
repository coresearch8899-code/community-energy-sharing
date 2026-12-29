"""Fetch Crossref metadata for every cited DOI (keyed by citation label) -> results/refs_final.json.
Non-DOI items (legislation, reports, proceedings without DOI) are added manually below."""
import json, time, urllib.request
from common import RES

DOIS = {
 # temporal resolution / self-consumption
 "wright2007": "10.1016/j.apenergy.2006.09.008", "luthander2015": "10.1016/j.apenergy.2014.12.028",
 "beck2016": "10.1016/j.apenergy.2016.04.050", "cao2014": "10.1016/j.apenergy.2014.04.075",
 "hoevenaars2012": "10.1016/j.renene.2011.11.013", "widen2009": "10.1016/j.solener.2009.07.007",
 "salom2014": "10.1016/j.apenergy.2014.09.018", "mwampashi2024": "10.1016/j.enpol.2024.114305",
 # communities, sharing, P2P
 "parag2016": "10.1038/nenergy.2016.32", "tushar2020": "10.1109/tsg.2020.2969657", "sousa2019": "10.1016/j.rser.2019.01.036",
 "gjorgievski2021": "10.1016/j.renene.2021.01.078", "moret2019": "10.1109/tpwrs.2018.2808961",
 "long2018": "10.1016/j.apenergy.2018.05.097", "fina2019": "10.1016/j.energy.2019.116148",
 "cielo2021": "10.1016/j.jclepro.2021.128217", "barabino2023": "10.1016/j.segan.2023.101187",
 "lowitzsch2020": "10.1016/j.rser.2019.109489", "mengelkamp2018": "10.1016/j.apenergy.2017.06.054",
 "roberts2019": "10.1016/j.apenergy.2019.04.001", "gianaroli2024": "10.1016/j.enbuild.2024.114158",
 "madrigal2026": "10.1016/j.apenergy.2026.127469", "silva2027": "10.1016/j.apenergy.2026.129279",
 "abedrabboh2025": "10.1016/j.apenergy.2025.126508", "roy2023": "10.1016/j.jclepro.2023.136001",
 "sironja2025": "10.1016/j.energy.2025.138911", "mota2024": "10.1016/j.renene.2023.119812",
 "tan2024": "10.1016/j.renene.2024.120435", "bertsch2017": "10.1016/j.apenergy.2017.06.055",
 # flexibility
 "lund2015": "10.1016/j.rser.2015.01.057", "junker2018": "10.1016/j.apenergy.2018.05.037",
 "vigna2018": "10.1016/j.scs.2018.01.038",
 # network
 "tarashandeh2024": "10.1016/j.apenergy.2023.122240", "ping2026": "10.1016/j.apenergy.2025.127195",
 "mulenga2020": "10.1016/j.ijepes.2019.105445", "tonkoski2011": "10.1109/tste.2010.2098483",
 "baran1989": "10.1109/61.25627", "thurner2018": "10.1109/tpwrs.2018.2829021", "meinecke2020": "10.3390/en13123290",
 # data, imputation, anomalies
 "wang2019": "10.1109/tsg.2018.2818167", "peppanen2016": "10.1109/isgt.2016.7781213",
 "himeur2021": "10.1016/j.apenergy.2021.116601", "piscitelli2026": "10.1016/j.enbuild.2026.117829",
 "zhang2026": "10.1016/j.renene.2025.124576", "xiong2026": "10.1016/j.apenergy.2026.128101",
 "yang2026": "10.1063/5.0335875", "guerra2027": "10.1016/j.nxener.2026.101156",
 "che2018": "10.1038/s41598-018-24271-9", "karniadakis2021": "10.1038/s42254-021-00314-5",
 "chen2016": "10.1145/2939672.2939785", "huber1964": "10.1214/aoms/1177703732",
 "milanese1991": "10.1016/0005-1098(91)90134-n", "bertsimas2004": "10.1287/opre.1030.0065",
 "kunsch1989": "10.1214/aos/1176347265",
 # datasets / tools
 "wiese2019": "10.1016/j.apenergy.2018.11.097", "ratnam2017": "10.1080/14786451.2015.1100196",
 "murray2017": "10.1038/sdata.2016.122", "holmgren2018": "10.21105/joss.00884",
 "ineichen2002": "10.1016/s0038-092x(02)00045-2", "huangfu2018": "10.1007/s12532-017-0130-5",
 # carbon / economics
 "siler2012": "10.1021/es300145v", "bertolini2025": "10.1016/j.apenergy.2025.125992",
 "benamor2025": "10.1016/j.apenergy.2025.126265", "chaianong2020": "10.1016/j.renene.2019.06.159",
 "hirth2013": "10.1016/j.eneco.2013.02.004",
}

MANUAL = {
 "cao2018brits": "W. Cao, D. Wang, J. Li, H. Zhou, L. Li, Y. Li, BRITS: Bidirectional recurrent imputation for time series, in: Advances in Neural Information Processing Systems 31 (NeurIPS 2018), 2018, pp. 6775-6785.",
 "durbin2012": "J. Durbin, S.J. Koopman, Time Series Analysis by State Space Methods, 2nd ed., Oxford University Press, Oxford, 2012.",
 "lahiri2003": "S.N. Lahiri, Resampling Methods for Dependent Data, Springer, New York, 2003. https://doi.org/10.1007/978-1-4757-3803-2.",
 "eu2018red": "European Parliament and Council of the European Union, Directive (EU) 2018/2001 on the promotion of the use of energy from renewable sources (recast), Official Journal of the European Union L 328 (2018) 82-209.",
 "eu2019iemd": "European Parliament and Council of the European Union, Directive (EU) 2019/944 on common rules for the internal market for electricity, Official Journal of the European Union L 158 (2019) 125-199.",
 "ieefa2026": "Institute for Energy Economics and Financial Analysis (IEEFA), Reforming Thailand's rooftop solar policy framework to reduce gas dependence, IEEFA report, August 2026. https://ieefa.org/resources/reforming-thailands-rooftop-solar-policy-framework-reduce-gas-dependence (accessed 6 December 2026).",
 "erc2026ft": "Office of the Energy Regulatory Commission (ERC), Clarification of public comments on the automatic tariff adjustment (Ft) for January-April 2026 [in Thai], ERC, Bangkok, 2025. https://www.erc.or.th/web-upload/200xf869baf82be74c18cc110e974eea8d5c/filecenter/clarifying/Clarified%20Opinion%20Document%20Ft%20January-April%202026_Final.pdf (accessed 10 December 2026).",
 "pea2026solar": "Provincial Electricity Authority (PEA), Open for applications: purchase of electricity from rooftop solar for the residential sector, 2026 [in Thai], PEA corporate news, 3 July 2026. https://www.pea.co.th/news/corporate-news/2133 (accessed 10 December 2026).",
 "tgo2026cfo": "Thailand Greenhouse Gas Management Organization (TGO), Emission factors from secondary data for carbon footprint for organization (Emission Factor CFO), update February 2026, in force from 1 January 2026 [in Thai], TGO, Bangkok, 2026. https://thaicarbonlabel.tgo.or.th/index.php?lang=TH&mod=YjNKbllXNXBlbUYwYVc5dVgyVnRhWE56YVc5dQ (accessed 10 December 2026).",
 "tgo2025tver": "Thailand Greenhouse Gas Management Organization (TGO), Emission factor from electricity generation/consumption for greenhouse gas mitigation projects and activities, announced 28 May 2025, Carbon Credit Certification Office, TGO, Bangkok, 2025. https://tver.tgo.or.th/database/Uploads/Document/f4d7230b-05b4-4a03-adcf-b4123fb3a224.pdf (accessed 10 December 2026).",
 "pecan": "Pecan Street Inc., Dataport: 1-minute circuit-level data, 10-home sample (Real Power, Main Panel and Solar), 23-25 August 2018. https://www.pecanstreet.org/dataport/ (accessed 6 December 2026).",
 "en50160": "CENELEC, EN 50160: Voltage characteristics of electricity supplied by public electricity networks, European Committee for Electrotechnical Standardization, Brussels, 2010.",
}


def fetch(doi):
    req = urllib.request.Request("https://api.crossref.org/works/" + doi, headers={"User-Agent": "reference-checker/1.0"})
    m = json.load(urllib.request.urlopen(req, timeout=30))["message"]
    return {"doi": m.get("DOI"), "title": (m.get("title") or [""])[0],
            "authors": [(a.get("given", ""), a.get("family", a.get("name", ""))) for a in m.get("author", [])],
            "journal": (m.get("container-title") or [""])[0], "short": (m.get("short-container-title") or [""])[0],
            "year": ((m.get("published-print") or m.get("issued") or {}).get("date-parts") or [[None]])[0][0],
            "volume": m.get("volume"), "issue": m.get("issue"), "page": m.get("page"),
            "article_number": m.get("article-number"), "type": m.get("type")}


out = {}
for k, d in DOIS.items():
    try:
        out[k] = fetch(d)
        r = out[k]
        print(k, r["year"], r["short"] or r["journal"], r["volume"], r["page"] or r["article_number"])
    except Exception as ex:
        print("FAIL", k, d, ex)
    time.sleep(0.3)
for k, v in MANUAL.items():
    out[k] = {"manual": v}
json.dump(out, open(RES / "refs_final.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
