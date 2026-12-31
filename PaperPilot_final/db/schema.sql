CREATE TABLE papers(id INTEGER PRIMARY KEY, title TEXT, year INTEGER, file TEXT);
CREATE TABLE models(id INTEGER PRIMARY KEY, paper_id INTEGER REFERENCES papers(id), name TEXT, params_millions REAL);
CREATE TABLE results(id INTEGER PRIMARY KEY, model_id INTEGER REFERENCES models(id), dataset TEXT, metric TEXT, value REAL);
