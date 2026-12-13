# Data – EBM + Semantic Embeddings (TinyBERT) Pilot

Place CSV files here:

- **global_power_plant.csv** – [WRI Global Power Plant Database](https://datasets.wri.org/dataset/globalpowerplantdatabase)  
  Expected columns: `country`, `primary_fuel`, `capacity_mw`, `generation_gwh` (or `generation_gwh_2013`)

- **esg_country.csv** – World Bank ESG (optional).  
  If missing, the notebook uses **Carbon_(CO2)_Emissions_by_Country.csv** (Kaggle) in the project root: [Kaggle CO2 by country](https://www.kaggle.com/datasets/ravindrasinghrana/carbon-co2-emissions). Columns: `Country`, `Date`, `Kilotons of Co2`, `Metric Tons Per Capita`, `Region`.
