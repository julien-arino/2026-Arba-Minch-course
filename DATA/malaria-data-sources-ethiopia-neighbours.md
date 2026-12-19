# Malaria data sources for Ethiopia and neighbouring countries

Compiled on 18 December 2026.

Ethiopia shares land borders with six countries: Djibouti, Eritrea, Kenya, Somalia, South Sudan and Sudan. A practical complication when assembling regional malaria data is that the World Health Organization (WHO) splits these seven countries across two regional offices: Ethiopia, Eritrea, Kenya and South Sudan belong to **WHO AFRO**, whereas Djibouti, Somalia and Sudan belong to **WHO EMRO**. Cross-country time series therefore usually start from global repositories, supplemented by regional bulletins and country-specific surveillance archives.

This document catalogues primary data sources by type and distinguishes empirical surveillance or survey observations from modelled burden estimates.

## 1. Global harmonised databases and APIs

These sources provide consistent national annual series across Ethiopia and all six neighbouring countries.

* **WHO World malaria report 2026 and Excel annexes** (published 9 December 2026)
  * Report: [World malaria report 2026](https://www.who.int/publications/i/item/9789240127111)
  * Downloadable Excel tables: [Annexes: World malaria report 2026](https://www.who.int/publications/m/item/annexes-world-malaria-report-2026)
  * *Contents*: Reported cases by health sector (2025, Annex 3C), by confirmation method (2015–2025, Annex 3D) and by *Plasmodium* species (2015–2025, Annex 3E); reported deaths (2015–2025, Annex 3F); modelled estimated cases, deaths and populations at risk (2000–2025, Annex 3G); commodities and funding (Annexes 3H–3I); household survey summaries (2019–2025, Annex 3J). WHO also publishes standalone country profiles (e.g., [Ethiopia 2025 country profile](https://www.who.int/publications/m/item/malaria-2025-ethiopia-country-profile)).
* **WHO Global Health Observatory (GHO) and OData API**
  * Web portal: [GHO Malaria theme](https://www.who.int/data/gho/data/themes/malaria) and [WHO Data Portal](https://data.who.int/indicators/i/B868307/442CEA8)
  * API documentation: [GHO OData API](https://www.who.int/data/gho/info/gho-odata-api) (endpoint: `https://ghoapi.azureedge.net/api/`)
  * *Contents*: Machine-readable JSON/OData access to reported indicators (e.g., `MALARIA_CONF_CASES`) and WHO modelled estimates (cases, incidence per 1,000 population at risk and deaths), filterable by ISO-3 country codes (`ETH`, `DJI`, `ERI`, `KEN`, `SOM`, `SSD`, `SDN`).
* **Malaria Atlas Project (MAP)**
  * Data platform: [MAP Data Platform](https://data.malariaatlas.org/)
  * Programmatic access: R package `malariaAtlas` (CRAN)
  * *Contents*: Geocoded community parasite-rate survey points and vector occurrence records (empirical), together with 5 km gridded and administrative-level modelled surfaces for *P. falciparum* and *P. vivax* prevalence, clinical incidence, mortality, ITN access and use, IRS coverage and treatment seeking.
* **IHME Global Burden of Disease (GBD)**
  * Query tool: [GBD Results Tool](https://vizhub.healthdata.org/gbd-results/)
  * *Contents*: Modelled annual incidence, prevalence, mortality and DALYs (1990–2023) disaggregated by age and sex for all seven countries.
* **The Global Fund Data Explorer**
  * Portal: [Global Fund Data Explorer](https://data.theglobalfund.org/) (e.g., [Ethiopia annual results](https://data.theglobalfund.org/location/ETH/results))
  * *Contents*: Grant disbursements, LLINs distributed, malaria cases treated and programmatic performance indicators across Ethiopia and all neighbouring countries.
* **UNICEF, World Bank and Our World in Data**
  * [UNICEF Malaria Data](https://data.unicef.org/topic/child-health/malaria/): under-five ITN use, care-seeking, diagnostic testing and child mortality compiled from DHS, MIS, MICS and WHO.
  * [World Bank Open Data](https://data.worldbank.org/) and [Our World in Data: Malaria](https://ourworldindata.org/malaria): repackaged WHO and IHME annual indicators with direct CSV downloads and R/Python API wrappers (`WDI`, `wbdata`).
* **Severe Malaria Observatory (MMV)**
  * Country profiles: [Ethiopia](https://www.severemalaria.org/countries/ethiopia), [Kenya](https://www.severemalaria.org/countries/kenya), [Sudan](https://www.severemalaria.org/countries/sudan) and [South Sudan](https://www.severemalaria.org/countries/south-sudan)
  * *Contents*: Regularly updated summaries of national strategic plans, treatment policies, vaccine rollouts (R21/RTS,S), funding and surveillance metrics with primary citations.

## 2. Regional and country-level routine surveillance

Higher-frequency (weekly or monthly) and subnational routine data are uneven across the region and are mostly distributed as PDF bulletins, DHIS2 exports or research deposits rather than live public APIs.

### Regional surveillance hubs

* **WHO AFRO** (Ethiopia, Eritrea, Kenya and South Sudan): [WHO AFRO Malaria portal](https://www.afro.who.int/health-topics/malaria), Weekly Bulletin on Outbreaks and Other Emergencies (archived in WHO IRIS) and the [Integrated African Health Observatory (iAHO)](https://aho.afro.who.int/analytics-dashboard/af).
* **WHO EMRO** (Djibouti, Somalia and Sudan): [EMRO Malaria epidemiological situation](https://www.emro.who.int/malaria-and-vector-borne-and-neglected-tropical-diseases/epidemiological-situation/index.html) and [EMRO country pages](https://www.emro.who.int/malaria/countries/).
* **Africa CDC**: [Africa Health Knowledge Hub](https://khub.africacdc.org/) for Weekly Epidemic Intelligence Reports covering outbreak signals across all seven countries.

### Country-specific surveillance sources

| Country | WHO region | Main public surveillance sources and open datasets |
| --- | --- | --- |
| **Ethiopia** | AFRO | [EPHI Weekly Epidemiological Bulletins](https://ephi.gov.et/download/weekly-epidemiological-bulletin/) (weekly PHEM/IDSR case and death counts, PDF); [EPHI/NDMC Health Data Analytics and Visualization Hub](https://vizhub.ephi.gov.et/) (regional malaria incidence and mortality); WHO Ethiopia Public Health Emergencies Weekly Bulletins and Disease Outbreak News (e.g., [2024-DON542](https://www.who.int/emergencies/disease-outbreak-news/item/2024-DON542)). Routine facility DHIS2 data require a request to the Ministry of Health or EPHI. |
| **Kenya** | AFRO | Open county-level panel on Zenodo: [Monthly malaria surveillance data for 47 counties in Kenya, 2015–2025](https://zenodo.org/records/20051237) (CC-BY 4.0, KHIS/NMCP monthly incidence paired with ERA5, CHIRPS, MODIS NDVI, ITN coverage, elevation and WorldPop). Routine KHIS (DHIS2) exports are otherwise accessed via the Division of National Malaria Programme (DNMP) and [Kenya Malaria Strategy reports](https://www.afro.who.int/sites/default/files/2025-03/Kenya%20Malaria%20Strategy%20%7C%202023-2027.pdf). |
| **South Sudan** | AFRO | [WHO South Sudan Weekly IDSR Epidemiological Bulletins](https://www.afro.who.int/countries/south-sudan/publications) (published regularly through late 2026 with weekly outpatient malaria counts, deaths and endemic-channel plots) and [South Sudan NBS survey portal](https://nbs.gov.ss/publications/Surveys_Assessments.php). |
| **Sudan** | EMRO | WHO EMRO Sudan Health Spotlights (e.g., [August 2026](https://www.emro.who.int/images/stories/sudan/Sudan-Health-Spotlight-August-2026.pdf)), FMoH EWARS summaries and [HDX Sudan datasets](https://data.humdata.org/group/sdn). Historical subnational FMoH analyses are available in peer-reviewed studies (e.g., [PMC9387890](https://pmc.ncbi.nlm.nih.gov/articles/PMC9387890/)). |
| **Somalia** | EMRO | WHO EMRO Somalia EWARN / EPI-Watch bulletins (PDFs via [WHO EMRO country pages](https://www.emro.who.int/malaria/countries/)), [Somaliland Ministry of Health Development](https://somalilandmohd.com/) weekly IDSR bulletins (Somaliland reports separately from federal Somalia) and [HDX Somalia datasets](https://data.humdata.org/group/som). |
| **Eritrea** | AFRO | No open public subnational dashboard; rely on WHO WMR Excel annexes, WHO GHO, [HDX Eritrea WHO indicators](https://data.humdata.org/en/dataset/who-data-for-eri) and peer-reviewed NMCP surveillance studies. |
| **Djibouti** | EMRO | No open public subnational dashboard; rely on WHO WMR annexes, WHO EMRO summaries, WHO Malaria Threats Map and published PNLP molecular and clinical surveillance studies (e.g., [Djibouti City molecular surveillance](https://pmc.ncbi.nlm.nih.gov/articles/PMC11592001/)). |

## 3. Household and community malariometric surveys

These provide empirical parasite prevalence (RDT or microscopy), ITN ownership and use, IRS coverage, IPTp and fever care-seeking.

* **The DHS Program and Malaria Indicator Surveys (MIS)**
  * Portals: [DHS Program](https://dhsprogram.com/), [DHS Indicator API](https://api.dhsprogram.com/) and [Malaria Indicator Surveys portal](https://www.malariasurveys.org/)
  * Key surveys in the region:
    * **Ethiopia**: DHS 2024–25 (recently released), DHS 2016 and 2019; MIS 2007, 2011 and 2015 ([Ethiopia MIS 2015 report](https://www.malariasurveys.org/documents/Ethiopia_MIS_2015.pdf)).
    * **Kenya**: MIS 2007, 2010, 2015, 2020 ([KNBS microdata](https://statistics.knbs.or.ke/nada/index.php/catalog/111)) and 2025 ([Kenya MIS 2025](https://dhsprogram.com/methodology/survey/survey-display-622.cfm)); DHS 2022 and Interim/Mini DHS 2025–26.
    * **South Sudan**: MIS 2009, 2013, 2017 and 2023 ([SSMIS 2023 report](https://nbs.gov.ss/assets/images/Malaria%20Indicator%20Survey%20Report%20(MIS)%20in%20South%20Sudan%202023.pdf)).
    * **Sudan**: MIS 2016 (FMoH; summary analyses in published literature and WHO WMR annexes).
    * **Somalia**: Somali Health and Demographic Survey (SHDS) 2020 ([SNBS microdata catalogue](https://microdata.nbs.gov.so/index.php/catalog/50/datafile/F3/V4943)).
* **UNICEF Multiple Indicator Cluster Surveys (MICS)**
  * Portal: [UNICEF MICS Surveys](https://mics.unicef.org/surveys)
  * *Contents*: Microdata and reports filling DHS gaps in Somalia, Sudan, South Sudan (including MICS7 2025), Djibouti and Kenya.
* **Historical community parasite-prevalence archives (KEMRI-Wellcome Trust / Harvard Dataverse)**
  * Snow (2017), *The prevalence of Plasmodium falciparum in sub-Saharan Africa since 1900*: 50,424 geocoded community surveys across sub-Saharan Africa (1900–2015), CC-BY 4.0, [DOI: 10.7910/DVN/Z29FR0](https://doi.org/10.7910/DVN/Z29FR0) ([Nature paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC5660624/)).
  * Alegana et al. (2021), *Plasmodium falciparum parasite prevalence in East Africa* (2010–2020): 18,940 age-standardised surveys including 7,122 in Kenya ([PLOS Global Public Health](https://journals.plos.org/globalpublichealth/article?id=10.1371/journal.pgph.0000014)).

## 4. Vectors, drug resistance, diagnostic threats and genomics

In the Horn of Africa, surveillance trends cannot be interpreted cleanly without data on biological threats: invasive *Anopheles stephensi*, *pfhrp2/3* gene deletions and *Pfkelch13* artemisinin partial resistance.

* **WHO Malaria Threats Map**: [apps.who.int/malaria/maps/threats](https://apps.who.int/malaria/maps/threats/). Downloadable site-level tables (updated through 2026) covering four modules: invasive vectors (*An. stephensi* detections across Djibouti, Ethiopia, Somalia, Sudan, Eritrea and Kenya), vector insecticide resistance, *pfhrp2/3* gene deletions and antimalarial drug efficacy and resistance.
* **WWARN / Infectious Diseases Data Observatory (IDDO)**: [iddo.org/wwarn](https://www.iddo.org/wwarn). Individual patient clinical trial data, molecular resistance trackers and living systematic reviews for antimalarial efficacy.
* **MalariaGEN**: [Parasite data guide (Pf7/Pf8, Pv4)](https://malariagen.github.io/parasite-data/landing-page.html) and [Vector Observatory (Ag3, Af1 and *An. stephensi*)](https://malariagen.github.io/vector-data/ag3/cloud.html). Cloud-accessible genomic datasets via the `malariagen_data` Python package, including isolates from Ethiopia, Kenya and Sudan.
* **VectorBase (VEuPathDB)**: [vectorbase.org](https://vectorbase.org/vectorbase/app). Vector genomes, population biology and insecticide-resistance records with REST API access.
* **African anopheline occurrence inventory**: Kyalo et al. / Snow (2017), 13,331 geocoded vector survey sites (1898–2016) archived on Harvard Dataverse ([Wellcome Open Research](https://wellcomeopenresearch.org/articles/2-57)).

## 5. Humanitarian, refugee and event-based sources

Cross-border displacement between Ethiopia, Sudan, South Sudan, Somalia and Eritrea is a major driver of local outbreaks and surveillance gaps.

* **Humanitarian Data Exchange (HDX)**: [data.humdata.org](https://data.humdata.org/). Hosts auto-updated WHO malaria indicator CSVs by country alongside subnational health-cluster and crisis datasets for Ethiopia, Sudan, South Sudan, Somalia and Kenya.
* **ReliefWeb (OCHA)**: [reliefweb.int/topics/health](https://reliefweb.int/topics/health). Searchable archive and API of situation reports, outbreak bulletins and health cluster updates from WHO, EPHI, FMoH and NGOs.
* **UNHCR Operational Data Portal**: [data.unhcr.org](https://data.unhcr.org/) (e.g., [Ethiopia portal](https://data.unhcr.org/en/country/eth)). Cross-border refugee populations and camp locations; UNHCR's integrated Refugee Health Information System (iRHIS) and SENS reports provide camp-level morbidity figures where national routine systems have poor coverage.
* **Event-based surveillance**: ProMED-mail and [WHO Disease Outbreak News](https://www.who.int/emergencies/disease-outbreak-news/item/2024-DON542) provide early qualitative and count alerts useful for outbreak timing, though unstandardised for rate estimation.

## 6. Key data limitations in the region

* **Observed vs modelled series**: Routine case counts (WMR Annexes 3C–3F, EPHI/IDSR bulletins, KHIS) reflect only patients who seek care at reporting facilities and receive a test. WHO WMR Annex 3G, MAP and IHME GBD apply adjustment models for care-seeking, testing and reporting completeness, so raw counts and modelled estimates should not be mixed in the same series.
* **Species mix**: Contrary to most of sub-Saharan Africa, Ethiopia, Eritrea, Djibouti and Sudan have substantial *P. vivax* transmission alongside *P. falciparum*. Use species-disaggregated tables (WMR Annex 3E, MAP *Pf* and *Pv* layers) when possible.
* **Diagnostic and vector shifts**: High prevalence of *pfhrp2/3* deletions in Eritrea, Ethiopia, Djibouti and Sudan causes false-negative HRP2-based RDTs until countries switch test kits, creating step changes in reported incidence. Meanwhile, *An. stephensi* establishment introduces urban dry-season transmission not captured by older rural-vector models.
* **Conflict and administrative disruptions**: Civil conflict in Sudan (since April 2023), insecurity in parts of Ethiopia, South Sudan and Somalia, health-facility closures and subnational boundary restructurings (such as the splitting of Ethiopia's former SNNPR) cause missing reports and denominator mismatches that can look like sudden declines in raw surveillance curves.
