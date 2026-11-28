# SQL-2 error analysis

Multi-label: a failure can have several labels, so shares can exceed 100%.
Labels from execution errors, the official per-clause comparison (parsed predictions only) and a structural comparison with sqlglot; see `text2sql.eval.taxonomy`.

| Label | base_zero_shot-9e1ee1d9a9 | base_few_shot-ee49648c0b | groq_qwen27b_few_shot-bee4e73a84 | gemini_pool_few_shot-a267a38106 |
|---|---|---|---|---|
| failures / n | 377 / 1034 | 363 / 1034 | 36 / 200 | 35 / 200 |
| schema_linking | 312 (83%) | 308 (85%) | 25 (69%) | 21 (60%) |
| unknown_column | 170 (45%) | 153 (42%) | 0 (0%) | 0 (0%) |
| unknown_table | 3 (1%) | 5 (1%) | 0 (0%) | 0 (0%) |
| column_selection | 162 (43%) | 191 (53%) | 22 (61%) | 20 (57%) |
| table_selection | 191 (51%) | 184 (51%) | 10 (28%) | 4 (11%) |
| join | 43 (11%) | 47 (13%) | 2 (6%) | 4 (11%) |
| aggregation | 69 (18%) | 70 (19%) | 3 (8%) | 5 (14%) |
| filter | 119 (32%) | 140 (39%) | 9 (25%) | 10 (29%) |
| group_having | 76 (20%) | 64 (18%) | 11 (31%) | 7 (20%) |
| order_limit | 40 (11%) | 34 (9%) | 3 (8%) | 3 (9%) |
| nested_or_set | 94 (25%) | 89 (25%) | 10 (28%) | 9 (26%) |
| values_or_literals | 75 (20%) | 71 (20%) | 12 (33%) | 13 (37%) |
| syntax_or_format | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) |
| execution_failure | 179 (47%) | 161 (44%) | 0 (0%) | 0 (0%) |
| empty_result | 48 (13%) | 34 (9%) | 6 (17%) | 8 (23%) |
| generation_failure | 5 (1%) | 5 (1%) | 0 (0%) | 2 (6%) |
| wrong_database | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) |
| other | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) |
| EX right, EM wrong (not a failure) | 291 | 160 | 35 | 17 |

## Label definitions

- **schema_linking**: any column/table linking error (the four labels below)
- **unknown_column**: SQLite error 'no such column': a column that does not exist where used
- **unknown_table**: SQLite error 'no such table'
- **column_selection**: wrong columns: official SELECT mismatch (parsed predictions), a column the gold query does not use, or a different number of SELECT expressions (sqlglot)
- **table_selection**: the set of tables read differs from the gold query
- **join**: different number of joins with the same tables, or an ambiguous-column error
- **aggregation**: aggregate functions differ, the official SELECT differs only in aggregates, or SQLite reports aggregate misuse
- **filter**: WHERE present/absent or number-of-conditions mismatch, or official WHERE mismatch
- **group_having**: GROUP BY / HAVING present/absent mismatch or official GROUP mismatch
- **order_limit**: ORDER BY / LIMIT present/absent mismatch or official ORDER mismatch
- **nested_or_set**: nested SELECT or INTERSECT/UNION/EXCEPT mismatch, or official IUEN mismatch
- **values_or_literals**: official exact match (which ignores values) is 1 but EX is 0, or the prediction uses a literal the gold query does not (e.g. 'Haiti' vs 'haiti'; SQLite compares case-sensitively)
- **syntax_or_format**: unparsable or rejected SQL
- **execution_failure**: any SQLite runtime error or timeout
- **empty_result**: executed, returned no rows while the gold query returns rows
- **generation_failure**: no ```sql block or the model call failed
- **wrong_database**: not applicable: the database is given in this protocol (always 0)
- **other**: a failure no rule explains (structure and clauses look the same)

## Representative examples: base_zero_shot-9e1ee1d9a9

### schema_linking - dev-0151 (car_1, extra)

- **Question:** Which distinctive models are produced by maker with the full name General Motors or weighing more than 3500?
- **Gold:** `SELECT DISTINCT T2.Model FROM CAR_NAMES AS T1 JOIN MODEL_LIST AS T2 ON T1.Model  =  T2.Model JOIN CAR_MAKERS AS T3 ON T2.Maker  =  T3.Id JOIN CARS_DATA AS T4 ON T1.MakeId  =  T4.Id WHERE T3.FullName  =  'General Motors' OR T4.weight  >  3500;`
- **Predicted:** `SELECT DISTINCT T2.Model FROM car_makers AS T1 INNER JOIN model_list AS T2 ON T1.Id = T2.Maker WHERE T1.FullName = 'General Motors' OR T2.Weight > 3500`
- **Outcome:** execution_error (no such column: T2.Weight)
- **Labels:** schema_linking, unknown_column, table_selection, execution_failure
- **Why:** no such column: T2.Weight; tables missing ['car_names', 'cars_data'], extra []

<details><summary>Relevant schema</summary>

```sql
CREATE TABLE car_makers (
  Id NUMBER,
  Maker TEXT,
  FullName TEXT,
  Country TEXT,
  PRIMARY KEY (Id)
);

CREATE TABLE model_list (
  ModelId NUMBER,
  Maker NUMBER,
  Model TEXT,
  PRIMARY KEY (ModelId),
  FOREIGN KEY (Maker) REFERENCES car_makers(Id)
);

CREATE TABLE car_names (
  MakeId NUMBER,
  Model TEXT,
  Make TEXT,
  PRIMARY KEY (MakeId),
  FOREIGN KEY (Model) REFERENCES model_list(Model)
);

CREATE TABLE cars_data (
  Id NUMBER,
  MPG TEXT,
  Cylinders NUMBER,
  Edispl NUMBER,
  Horsepower TEXT,
  Weight NUMBER,
  Accelerate NUMBER,
  Year NUMBER,
  PRIMARY KEY (Id),
  FOREIGN KEY (Id) REFERENCES car_names(MakeId)
);
```

</details>

### unknown_column - dev-0007 (concert_singer, medium)

- **Question:** What are the names and release years for all the songs of the youngest singer?
- **Gold:** `SELECT song_name ,  song_release_year FROM singer ORDER BY age LIMIT 1`
- **Predicted:** `SELECT T2.Song_Name, T2.Song_release_year
FROM singer AS T1
JOIN singer_in_concert AS T2 ON T1.Singer_ID = T2.Singer_ID
WHERE T1.Age = (SELECT MIN(Age) FROM singer)`
- **Outcome:** execution_error (no such column: T2.Song_Name)
- **Labels:** schema_linking, unknown_column, table_selection, aggregation, filter, order_limit, nested_or_set, execution_failure
- **Why:** no such column: T2.Song_Name; tables missing [], extra ['singer_in_concert']; aggregates gold {} vs pred {'min': 1}; WHERE has 1 conditions, gold 0; where extra; order_by/limit missing; nested_select extra

<details><summary>Relevant schema</summary>

```sql
CREATE TABLE singer (
  Singer_ID NUMBER,
  Name TEXT,
  Country TEXT,
  Song_Name TEXT,
  Song_release_year TEXT,
  Age NUMBER,
  Is_male,
  PRIMARY KEY (Singer_ID)
);
```

</details>

### unknown_table - dev-0446 (wta_1, easy)

- **Question:** What are the names of tournaments that have more than 10 matches?
- **Gold:** `SELECT tourney_name FROM matches GROUP BY tourney_name HAVING count(*)  >  10`
- **Predicted:** `SELECT DISTINCT T1.tourney_name FROM matches AS T1 JOIN tournaments AS T2 ON T1.tourney_id = T2.tourney_id GROUP BY T2.tourney_name HAVING COUNT(*) > 10`
- **Outcome:** execution_error (no such table: tournaments)
- **Labels:** schema_linking, unknown_table, table_selection, execution_failure
- **Why:** no such table: tournaments; tables missing [], extra ['tournaments']

<details><summary>Relevant schema</summary>

```sql
CREATE TABLE matches (
  best_of NUMBER,
  draw_size NUMBER,
  loser_age NUMBER,
  loser_entry TEXT,
  loser_hand TEXT,
  loser_ht NUMBER,
  loser_id NUMBER,
  loser_ioc TEXT,
  loser_name TEXT,
  loser_rank NUMBER,
  loser_rank_points NUMBER,
  loser_seed NUMBER,
  match_num NUMBER,
  minutes NUMBER,
  round TEXT,
  score TEXT,
  surface TEXT,
  tourney_date TIME,
  tourney_id TEXT,
  tourney_level TEXT,
  tourney_name TEXT,
  winner_age NUMBER,
  winner_entry TEXT,
  winner_hand TEXT,
  winner_ht NUMBER,
  winner_id NUMBER,
  winner_ioc TEXT,
  winner_name TEXT,
  winner_rank NUMBER,
  winner_rank_points NUMBER,
  winner_seed NUMBER,
  year NUMBER
);
```

</details>

### column_selection - dev-0112 (car_1, medium)

- **Question:** How much does the car accelerate that makes amc hornet sportabout (sw)?
- **Gold:** `SELECT T1.Accelerate FROM CARS_DATA AS T1 JOIN CAR_NAMES AS T2 ON T1.Id  =  T2.MakeId WHERE T2.Make  =  'amc hornet sportabout (sw)';`
- **Predicted:** `SELECT SUM(Accelerate) FROM cars_data WHERE Make = 'AMC' AND Model = 'Hornet Sportabout (SW)'`
- **Outcome:** execution_error (no such column: Make)
- **Labels:** schema_linking, unknown_column, column_selection, table_selection, aggregation, filter, values_or_literals, execution_failure
- **Why:** no such column: Make; tables missing ['car_names'], extra []; aggregates gold {} vs pred {'sum': 1}; columns not in gold ['model']; literals gold ['amc hornet sportabout (sw)'] vs pred ['AMC', 'Hornet Sportabout (SW)']; WHERE has 2 conditions, gold 1

<details><summary>Relevant schema</summary>

```sql
CREATE TABLE car_names (
  MakeId NUMBER,
  Model TEXT,
  Make TEXT,
  PRIMARY KEY (MakeId)
);

CREATE TABLE cars_data (
  Id NUMBER,
  MPG TEXT,
  Cylinders NUMBER,
  Edispl NUMBER,
  Horsepower TEXT,
  Weight NUMBER,
  Accelerate NUMBER,
  Year NUMBER,
  PRIMARY KEY (Id),
  FOREIGN KEY (Id) REFERENCES car_names(MakeId)
);
```

</details>

### table_selection - dev-0342 (cre_Doc_Template_Mgt, medium)

- **Question:** What are the different template type codes, and how many documents use each type?
- **Gold:** `SELECT T1.template_type_code ,  count(*) FROM Templates AS T1 JOIN Documents AS T2 ON T1.template_id  =  T2.template_id GROUP BY T1.template_type_code`
- **Predicted:** `SELECT T1.Template_Type_Code, COUNT(DISTINCT T2.Document_ID) AS Document_Count
FROM Ref_Template_Types AS T1
JOIN Templates AS T2 ON T1.Template_Type_Code = T2.Template_Type_Code
GROUP BY T1.Template_Type_Code`
- **Outcome:** execution_error (no such column: T2.Document_ID)
- **Labels:** schema_linking, unknown_column, column_selection, table_selection, execution_failure
- **Why:** no such column: T2.Document_ID; tables missing ['documents'], extra ['ref_template_types']; columns not in gold ['document_id']

<details><summary>Relevant schema</summary>

```sql
CREATE TABLE Templates (
  Template_ID NUMBER,
  Version_Number NUMBER,
  Template_Type_Code TEXT,
  Date_Effective_From TIME,
  Date_Effective_To TIME,
  Template_Details TEXT,
  PRIMARY KEY (Template_ID)
);

CREATE TABLE Documents (
  Document_ID NUMBER,
  Template_ID NUMBER,
  Document_Name TEXT,
  Document_Description TEXT,
  Other_Details TEXT,
  PRIMARY KEY (Document_ID),
  FOREIGN KEY (Template_ID) REFERENCES Templates(Template_ID)
);
```

</details>

### join - dev-0065 (pets_1, extra)

- **Question:** Find the first name and age of students who have a dog but do not have a cat as a pet.
- **Gold:** `SELECT T1.fname ,  T1.age FROM student AS T1 JOIN has_pet AS T2 ON T1.stuid  =  T2.stuid JOIN pets AS T3 ON T3.petid  =  T2.petid WHERE T3.pettype  =  'dog' AND T1.stuid NOT IN (SELECT T1.stuid FROM student AS T1 JOIN has_pet AS T2 ON T1.stuid  =  T2.stuid JOIN pets AS T3 ON T3.petid  =  T2.petid WHERE T3.pettype  =  'cat')`
- **Predicted:** `SELECT T1.Fname, T1.Age
FROM Student AS T1
JOIN Has_Pet AS T2 ON T1.StuID = T2.StuID
JOIN Pets AS T3 ON T2.PetID = T3.PetID
WHERE T3.PetType = 'Dog'
AND T3.PetID NOT IN (
  SELECT PetID
  FROM Pets
  WHERE PetType = 'Cat'
)`
- **Outcome:** empty_result
- **Labels:** schema_linking, column_selection, join, filter, values_or_literals, empty_result
- **Why:** official clause mismatch: WHERE; same tables, different number of joins; columns not in gold ['petid'] (gold uses ['stuid']); literals gold ['cat', 'dog'] vs pred ['Cat', 'Dog']; WHERE has 4 conditions, gold 6

<details><summary>Relevant schema</summary>

```sql
CREATE TABLE Student (
  StuID NUMBER,
  LName TEXT,
  Fname TEXT,
  Age NUMBER,
  Sex TEXT,
  Major NUMBER,
  Advisor NUMBER,
  city_code TEXT,
  PRIMARY KEY (StuID)
);

CREATE TABLE Has_Pet (
  StuID NUMBER,
  PetID NUMBER,
  FOREIGN KEY (StuID) REFERENCES Student(StuID),
  FOREIGN KEY (PetID) REFERENCES Pets(PetID)
);

CREATE TABLE Pets (
  PetID NUMBER,
  PetType TEXT,
  pet_age NUMBER,
  weight NUMBER,
  PRIMARY KEY (PetID)
);
```

</details>

### aggregation - dev-0850 (orchestra, medium)

- **Question:** Please show the record formats of orchestras in ascending order of count.
- **Gold:** `SELECT Major_Record_Format FROM orchestra GROUP BY Major_Record_Format ORDER BY COUNT(*) ASC`
- **Predicted:** `SELECT Major_Record_Format FROM orchestra ORDER BY COUNT(*) ASC`
- **Outcome:** execution_error (misuse of aggregate: COUNT())
- **Labels:** aggregation, group_having, execution_failure
- **Why:** misuse of aggregate: COUNT(); official clause mismatch: GROUP BY/HAVING; GROUP BY [] vs gold ['major_record_format']; group_by missing

<details><summary>Relevant schema</summary>

```sql
CREATE TABLE orchestra (
  Orchestra_ID NUMBER,
  Orchestra TEXT,
  Conductor_ID NUMBER,
  Record_Company TEXT,
  Year_of_Founded NUMBER,
  Major_Record_Format TEXT,
  PRIMARY KEY (Orchestra_ID)
);
```

</details>

### filter - dev-0065 (pets_1, extra)

- **Question:** Find the first name and age of students who have a dog but do not have a cat as a pet.
- **Gold:** `SELECT T1.fname ,  T1.age FROM student AS T1 JOIN has_pet AS T2 ON T1.stuid  =  T2.stuid JOIN pets AS T3 ON T3.petid  =  T2.petid WHERE T3.pettype  =  'dog' AND T1.stuid NOT IN (SELECT T1.stuid FROM student AS T1 JOIN has_pet AS T2 ON T1.stuid  =  T2.stuid JOIN pets AS T3 ON T3.petid  =  T2.petid WHERE T3.pettype  =  'cat')`
- **Predicted:** `SELECT T1.Fname, T1.Age
FROM Student AS T1
JOIN Has_Pet AS T2 ON T1.StuID = T2.StuID
JOIN Pets AS T3 ON T2.PetID = T3.PetID
WHERE T3.PetType = 'Dog'
AND T3.PetID NOT IN (
  SELECT PetID
  FROM Pets
  WHERE PetType = 'Cat'
)`
- **Outcome:** empty_result
- **Labels:** schema_linking, column_selection, join, filter, values_or_literals, empty_result
- **Why:** official clause mismatch: WHERE; same tables, different number of joins; columns not in gold ['petid'] (gold uses ['stuid']); literals gold ['cat', 'dog'] vs pred ['Cat', 'Dog']; WHERE has 4 conditions, gold 6

<details><summary>Relevant schema</summary>

```sql
CREATE TABLE Student (
  StuID NUMBER,
  LName TEXT,
  Fname TEXT,
  Age NUMBER,
  Sex TEXT,
  Major NUMBER,
  Advisor NUMBER,
  city_code TEXT,
  PRIMARY KEY (StuID)
);

CREATE TABLE Has_Pet (
  StuID NUMBER,
  PetID NUMBER,
  FOREIGN KEY (StuID) REFERENCES Student(StuID),
  FOREIGN KEY (PetID) REFERENCES Pets(PetID)
);

CREATE TABLE Pets (
  PetID NUMBER,
  PetType TEXT,
  pet_age NUMBER,
  weight NUMBER,
  PRIMARY KEY (PetID)
);
```

</details>

### group_having - dev-0230 (flight_2, extra)

- **Question:** What airline serves the most flights?
- **Gold:** `SELECT T1.Airline FROM AIRLINES AS T1 JOIN FLIGHTS AS T2 ON T1.uid  =  T2.Airline GROUP BY T1.Airline ORDER BY count(*) DESC LIMIT 1`
- **Predicted:** `SELECT T1.Airline
FROM flights AS T1
JOIN airlines AS T2 ON T1.Airline = T2.uid
GROUP BY T1.Airline
ORDER BY COUNT(*) DESC
LIMIT 1`
- **Outcome:** wrong_result
- **Labels:** schema_linking, column_selection, group_having
- **Why:** official clause mismatch: SELECT columns, GROUP BY/HAVING

<details><summary>Relevant schema</summary>

```sql
CREATE TABLE airlines (
  uid NUMBER,
  Airline TEXT,
  Abbreviation TEXT,
  Country TEXT,
  PRIMARY KEY (uid)
);

CREATE TABLE flights (
  Airline NUMBER,
  FlightNo NUMBER,
  SourceAirport TEXT,
  DestAirport TEXT,
  PRIMARY KEY (Airline)
);
```

</details>

### order_limit - dev-0006 (concert_singer, medium)

- **Question:** Show the name and the release year of the song by the youngest singer.
- **Gold:** `SELECT song_name ,  song_release_year FROM singer ORDER BY age LIMIT 1`
- **Predicted:** `SELECT T2.Song_Name, T2.Song_release_year
FROM singer AS T1
JOIN singer_in_concert AS T2 ON T1.Singer_ID = T2.Singer_ID
JOIN concert AS T3 ON T2.concert_ID = T3.concert_ID
WHERE T1.Age = (SELECT MIN(Age) FROM singer)
ORDER BY T2.Song_release_year`
- **Outcome:** execution_error (no such column: T2.Song_Name)
- **Labels:** schema_linking, unknown_column, table_selection, aggregation, filter, order_limit, nested_or_set, execution_failure
- **Why:** no such column: T2.Song_Name; tables missing [], extra ['concert', 'singer_in_concert']; aggregates gold {} vs pred {'min': 1}; WHERE has 1 conditions, gold 0; where extra; limit missing; nested_select extra

<details><summary>Relevant schema</summary>

```sql
CREATE TABLE singer (
  Singer_ID NUMBER,
  Name TEXT,
  Country TEXT,
  Song_Name TEXT,
  Song_release_year TEXT,
  Age NUMBER,
  Is_male,
  PRIMARY KEY (Singer_ID)
);
```

</details>

### nested_or_set - dev-0426 (museum_visit, extra)

- **Question:** What is the name of the visitor who visited both a museum opened before 2009 and a museum opened after 2011?
- **Gold:** `SELECT t1.name FROM visitor AS t1 JOIN visit AS t2 ON t1.id  =  t2.visitor_id JOIN museum AS t3 ON t3.Museum_ID  =  t2.Museum_ID WHERE t3.open_year  <  2009 INTERSECT SELECT t1.name FROM visitor AS t1 JOIN visit AS t2 ON t1.id  =  t2.visitor_id JOIN museum AS t3 ON t3.Museum_ID  =  t2.Museum_ID WHERE t3.open_year  >  2011`
- **Predicted:** `SELECT T2.Name
FROM visit AS T1
JOIN museum AS T2 ON T1.Museum_ID = T2.Museum_ID
WHERE T2.Open_Year < '2009' AND T2.Open_Year > '2011'`
- **Outcome:** empty_result
- **Labels:** schema_linking, column_selection, table_selection, filter, nested_or_set, empty_result
- **Why:** official clause mismatch: SELECT columns, WHERE, INTERSECT/UNION/EXCEPT/nested; tables missing ['visitor'], extra []; set_operation missing

<details><summary>Relevant schema</summary>

```sql
CREATE TABLE museum (
  Museum_ID NUMBER,
  Name TEXT,
  Num_of_Staff NUMBER,
  Open_Year TEXT,
  PRIMARY KEY (Museum_ID)
);

CREATE TABLE visitor (
  ID NUMBER,
  Name TEXT,
  Level_of_membership NUMBER,
  Age NUMBER,
  PRIMARY KEY (ID)
);

CREATE TABLE visit (
  Museum_ID NUMBER,
  visitor_ID TEXT,
  Num_of_Ticket NUMBER,
  Total_spent NUMBER,
  PRIMARY KEY (Museum_ID),
  FOREIGN KEY (visitor_ID) REFERENCES visitor(ID),
  FOREIGN KEY (Museum_ID) REFERENCES museum(Museum_ID)
);
```

</details>

### values_or_literals - dev-0064 (pets_1, hard)

- **Question:** What are the ids of the students who do not own cats as pets?
- **Gold:** `SELECT stuid FROM student EXCEPT SELECT T1.stuid FROM student AS T1 JOIN has_pet AS T2 ON T1.stuid  =  T2.stuid JOIN pets AS T3 ON T3.petid  =  T2.petid WHERE T3.pettype  =  'cat'`
- **Predicted:** `SELECT StuID FROM Student WHERE StuID NOT IN (SELECT StuID FROM Has_Pet WHERE PetType = 'Cat')`
- **Outcome:** execution_error (no such column: PetType)
- **Labels:** schema_linking, unknown_column, table_selection, filter, nested_or_set, values_or_literals, execution_failure
- **Why:** no such column: PetType; tables missing ['pets'], extra []; literals gold ['cat'] vs pred ['Cat']; WHERE has 3 conditions, gold 1; nested_select/set_operation extra

<details><summary>Relevant schema</summary>

```sql
CREATE TABLE Student (
  StuID NUMBER,
  LName TEXT,
  Fname TEXT,
  Age NUMBER,
  Sex TEXT,
  Major NUMBER,
  Advisor NUMBER,
  city_code TEXT,
  PRIMARY KEY (StuID)
);

CREATE TABLE Has_Pet (
  StuID NUMBER,
  PetID NUMBER,
  FOREIGN KEY (StuID) REFERENCES Student(StuID),
  FOREIGN KEY (PetID) REFERENCES Pets(PetID)
);

CREATE TABLE Pets (
  PetID NUMBER,
  PetType TEXT,
  pet_age NUMBER,
  weight NUMBER,
  PRIMARY KEY (PetID)
);
```

</details>

### execution_failure - dev-0071 (pets_1, medium)

- **Question:** Find the average and maximum age for each type of pet.
- **Gold:** `SELECT avg(pet_age) ,  max(pet_age) ,  pettype FROM pets GROUP BY pettype`
- **Predicted:** `SELECT PetType, AVG(Age) AS AvgAge, MAX(Age) AS MaxAge
FROM Pets
GROUP BY PetType`
- **Outcome:** execution_error (no such column: Age)
- **Labels:** schema_linking, unknown_column, column_selection, execution_failure
- **Why:** no such column: Age; columns not in gold ['age'] (gold uses ['pet_age'])

<details><summary>Relevant schema</summary>

```sql
CREATE TABLE Pets (
  PetID NUMBER,
  PetType TEXT,
  pet_age NUMBER,
  weight NUMBER,
  PRIMARY KEY (PetID)
);
```

</details>

### empty_result - dev-0713 (world_1, extra)

- **Question:** What language is predominantly spoken in Aruba?
- **Gold:** `SELECT T2.Language FROM country AS T1 JOIN countrylanguage AS T2 ON T1.Code  =  T2.CountryCode WHERE T1.Name  =  "Aruba" ORDER BY Percentage DESC LIMIT 1`
- **Predicted:** `SELECT T2.Language FROM city AS T1 INNER JOIN countrylanguage AS T2 ON T1.CountryCode = T2.CountryCode WHERE T1.Name = 'Aruba'`
- **Outcome:** empty_result
- **Labels:** schema_linking, table_selection, order_limit, empty_result
- **Why:** tables missing ['country'], extra ['city']; order_by/limit missing

<details><summary>Relevant schema</summary>

```sql
CREATE TABLE country (
  Code TEXT,
  Name TEXT,
  Continent TEXT,
  Region TEXT,
  SurfaceArea NUMBER,
  IndepYear NUMBER,
  Population NUMBER,
  LifeExpectancy NUMBER,
  GNP NUMBER,
  GNPOld NUMBER,
  LocalName TEXT,
  GovernmentForm TEXT,
  HeadOfState TEXT,
  Capital NUMBER,
  Code2 TEXT,
  PRIMARY KEY (Code)
);

CREATE TABLE countrylanguage (
  CountryCode TEXT,
  Language TEXT,
  IsOfficial TEXT,
  Percentage NUMBER,
  PRIMARY KEY (CountryCode),
  FOREIGN KEY (CountryCode) REFERENCES country(Code)
);
```

</details>

### generation_failure - dev-0040 (concert_singer, medium)

- **Question:** What is the name and country of origin of every singer who has a song with the word 'Hey' in its title?
- **Gold:** `SELECT name ,  country FROM singer WHERE song_name LIKE '%Hey%'`
- **Predicted:** `None`
- **Outcome:** no_sql (no ```sql block in the model output)
- **Labels:** generation_failure
- **Why:** no sql

<details><summary>Relevant schema</summary>

```sql
CREATE TABLE singer (
  Singer_ID NUMBER,
  Name TEXT,
  Country TEXT,
  Song_Name TEXT,
  Song_release_year TEXT,
  Age NUMBER,
  Is_male,
  PRIMARY KEY (Singer_ID)
);
```

</details>


## Representative examples: base_few_shot-ee49648c0b

### schema_linking - dev-0167 (car_1, extra)

- **Question:** Among the cars with more than lowest horsepower, which ones do not have more than 3 cylinders? List the car makeid and make name.
- **Gold:** `SELECT T2.MakeId ,  T2.Make FROM CARS_DATA AS T1 JOIN CAR_NAMES AS T2 ON T1.Id  =  T2.MakeId WHERE T1.Horsepower  >  (SELECT min(Horsepower) FROM CARS_DATA) AND T1.Cylinders  <=  3;`
- **Predicted:** `SELECT T1.MakeId ,  T1.Make FROM car_names AS T1 JOIN cars_data AS T2 ON T1.MakeId  =  T2.MakeId WHERE T2.Horsepower  >  (SELECT min(Horsepower) FROM cars_data) AND T2.Cylinders  <=  3`
- **Outcome:** execution_error (no such column: T2.MakeId)
- **Labels:** schema_linking, unknown_column, execution_failure
- **Why:** no such column: T2.MakeId

<details><summary>Relevant schema</summary>

```sql
CREATE TABLE car_names (
  MakeId NUMBER,
  Model TEXT,
  Make TEXT,
  PRIMARY KEY (MakeId)
);

CREATE TABLE cars_data (
  Id NUMBER,
  MPG TEXT,
  Cylinders NUMBER,
  Edispl NUMBER,
  Horsepower TEXT,
  Weight NUMBER,
  Accelerate NUMBER,
  Year NUMBER,
  PRIMARY KEY (Id),
  FOREIGN KEY (Id) REFERENCES car_names(MakeId)
);
```

</details>

### unknown_column - dev-0012 (concert_singer, hard)

- **Question:** List all song names by singers above the average age.
- **Gold:** `SELECT song_name FROM singer WHERE age  >  (SELECT avg(age) FROM singer)`
- **Predicted:** `SELECT T2.song_name FROM singer AS T1 JOIN singer_in_concert AS T2 ON T1.singer_id  =  T2.singer_id WHERE T1.age  >  (SELECT avg(age) FROM singer)`
- **Outcome:** execution_error (no such column: T2.song_name)
- **Labels:** schema_linking, unknown_column, table_selection, execution_failure
- **Why:** no such column: T2.song_name; tables missing [], extra ['singer_in_concert']

<details><summary>Relevant schema</summary>

```sql
CREATE TABLE singer (
  Singer_ID NUMBER,
  Name TEXT,
  Country TEXT,
  Song_Name TEXT,
  Song_release_year TEXT,
  Age NUMBER,
  Is_male,
  PRIMARY KEY (Singer_ID)
);
```

</details>

### unknown_table - dev-0446 (wta_1, easy)

- **Question:** What are the names of tournaments that have more than 10 matches?
- **Gold:** `SELECT tourney_name FROM matches GROUP BY tourney_name HAVING count(*)  >  10`
- **Predicted:** `SELECT DISTINCT T1.tourney_name FROM matches AS T1 JOIN tournaments AS T2 ON T1.tourney_id  =  T2.tourney_id GROUP BY T2.tourney_name HAVING count(*)  >  10`
- **Outcome:** execution_error (no such table: tournaments)
- **Labels:** schema_linking, unknown_table, table_selection, execution_failure
- **Why:** no such table: tournaments; tables missing [], extra ['tournaments']

<details><summary>Relevant schema</summary>

```sql
CREATE TABLE matches (
  best_of NUMBER,
  draw_size NUMBER,
  loser_age NUMBER,
  loser_entry TEXT,
  loser_hand TEXT,
  loser_ht NUMBER,
  loser_id NUMBER,
  loser_ioc TEXT,
  loser_name TEXT,
  loser_rank NUMBER,
  loser_rank_points NUMBER,
  loser_seed NUMBER,
  match_num NUMBER,
  minutes NUMBER,
  round TEXT,
  score TEXT,
  surface TEXT,
  tourney_date TIME,
  tourney_id TEXT,
  tourney_level TEXT,
  tourney_name TEXT,
  winner_age NUMBER,
  winner_entry TEXT,
  winner_hand TEXT,
  winner_ht NUMBER,
  winner_id NUMBER,
  winner_ioc TEXT,
  winner_name TEXT,
  winner_rank NUMBER,
  winner_rank_points NUMBER,
  winner_seed NUMBER,
  year NUMBER
);
```

</details>

### column_selection - dev-0935 (dog_kennels, extra)

- **Question:** Which breed do the most dogs have? Give me the breed name.
- **Gold:** `SELECT T1.breed_name FROM Breeds AS T1 JOIN Dogs AS T2 ON T1.breed_code  =  T2.breed_code GROUP BY T1.breed_name ORDER BY count(*) DESC LIMIT 1`
- **Predicted:** `SELECT T1.breed_name FROM dogs AS T1 JOIN breeds AS T2 ON T1.breed_code  =  T2.breed_code GROUP BY T1.breed_code ORDER BY count(*) DESC LIMIT 1`
- **Outcome:** execution_error (no such column: T1.breed_name)
- **Labels:** schema_linking, unknown_column, column_selection, group_having, execution_failure
- **Why:** no such column: T1.breed_name; columns not in gold ['breed_code']; GROUP BY ['breed_code'] vs gold ['breed_name']

<details><summary>Relevant schema</summary>

```sql
CREATE TABLE Breeds (
  breed_code TEXT,
  breed_name TEXT,
  PRIMARY KEY (breed_code)
);

CREATE TABLE Dogs (
  dog_id NUMBER,
  owner_id NUMBER,
  abandoned_yn TEXT,
  breed_code TEXT,
  size_code TEXT,
  name TEXT,
  age TEXT,
  date_of_birth TIME,
  gender TEXT,
  weight TEXT,
  date_arrived TIME,
  date_adopted TIME,
  date_departed TIME,
  PRIMARY KEY (dog_id),
  FOREIGN KEY (breed_code) REFERENCES Breeds(breed_code)
);
```

</details>

### table_selection - dev-0115 (car_1, hard)

- **Question:** How many car models are produced in the usa?
- **Gold:** `SELECT count(*) FROM MODEL_LIST AS T1 JOIN CAR_MAKERS AS T2 ON T1.Maker  =  T2.Id JOIN COUNTRIES AS T3 ON T2.Country  =  T3.CountryId WHERE T3.CountryName  =  'usa';`
- **Predicted:** `SELECT count(*) FROM car_makers WHERE country  =  'USA'`
- **Outcome:** wrong_result
- **Labels:** schema_linking, column_selection, table_selection, filter, values_or_literals
- **Why:** official clause mismatch: WHERE; tables missing ['countries', 'model_list'], extra []; columns not in gold ['country'] (gold uses ['countryname']); literals gold ['usa'] vs pred ['USA']

<details><summary>Relevant schema</summary>

```sql
CREATE TABLE countries (
  CountryId NUMBER,
  CountryName TEXT,
  Continent NUMBER,
  PRIMARY KEY (CountryId)
);

CREATE TABLE car_makers (
  Id NUMBER,
  Maker TEXT,
  FullName TEXT,
  Country TEXT,
  PRIMARY KEY (Id),
  FOREIGN KEY (Country) REFERENCES countries(CountryId)
);

CREATE TABLE model_list (
  ModelId NUMBER,
  Maker NUMBER,
  Model TEXT,
  PRIMARY KEY (ModelId),
  FOREIGN KEY (Maker) REFERENCES car_makers(Id)
);
```

</details>

### join - dev-0231 (flight_2, extra)

- **Question:** Find the abbreviation and country of the airline that has fewest number of flights?
- **Gold:** `SELECT T1.Abbreviation ,  T1.Country FROM AIRLINES AS T1 JOIN FLIGHTS AS T2 ON T1.uid  =  T2.Airline GROUP BY T1.Airline ORDER BY count(*) LIMIT 1`
- **Predicted:** `SELECT Abbreviation ,  Country FROM airlines WHERE uid  =  (SELECT airline FROM flights GROUP BY airline ORDER BY count(*) ASC LIMIT 1)`
- **Outcome:** wrong_result
- **Labels:** schema_linking, column_selection, join, filter, group_having, order_limit, nested_or_set
- **Why:** official clause mismatch: WHERE, GROUP BY/HAVING, ORDER BY; same tables, different number of joins; columns not in gold ['uid']; WHERE has 1 conditions, gold 0; where extra; nested_select extra

<details><summary>Relevant schema</summary>

```sql
CREATE TABLE airlines (
  uid NUMBER,
  Airline TEXT,
  Abbreviation TEXT,
  Country TEXT,
  PRIMARY KEY (uid)
);

CREATE TABLE flights (
  Airline NUMBER,
  FlightNo NUMBER,
  SourceAirport TEXT,
  DestAirport TEXT,
  PRIMARY KEY (Airline)
);
```

</details>

### aggregation - dev-0102 (car_1, extra)

- **Question:** What is the maker of the carr produced in the earliest year and what year was it?
- **Gold:** `SELECT T2.Make ,  T1.Year FROM CARS_DATA AS T1 JOIN CAR_NAMES AS T2 ON T1.Id  =  T2.MakeId WHERE T1.Year  =  (SELECT min(YEAR) FROM CARS_DATA);`
- **Predicted:** `SELECT T1.FullName ,  T1.Country ,  T2.Year FROM car_makers AS T1 JOIN car_names AS T2 ON T1.Id  =  T2.MakeId ORDER BY T2.Year ASC LIMIT 1`
- **Outcome:** execution_error (no such column: T2.Year)
- **Labels:** schema_linking, unknown_column, column_selection, table_selection, aggregation, filter, order_limit, nested_or_set, values_or_literals, execution_failure
- **Why:** no such column: T2.Year; tables missing ['cars_data'], extra ['car_makers']; aggregates gold {'min': 1} vs pred {}; columns not in gold ['country', 'fullname'] (gold uses ['make']); SELECT has 3 expressions, gold 2; literals gold [] vs pred ['1']; WHERE has 0 conditions, gold 1; where missing; order_by/limit extra; nested_select missing

<details><summary>Relevant schema</summary>

```sql
CREATE TABLE car_names (
  MakeId NUMBER,
  Model TEXT,
  Make TEXT,
  PRIMARY KEY (MakeId)
);

CREATE TABLE cars_data (
  Id NUMBER,
  MPG TEXT,
  Cylinders NUMBER,
  Edispl NUMBER,
  Horsepower TEXT,
  Weight NUMBER,
  Accelerate NUMBER,
  Year NUMBER,
  PRIMARY KEY (Id),
  FOREIGN KEY (Id) REFERENCES car_names(MakeId)
);
```

</details>

### filter - dev-0061 (pets_1, extra)

- **Question:** Find the major and age of students who do not have a cat pet.
- **Gold:** `SELECT major ,  age FROM student WHERE stuid NOT IN (SELECT T1.stuid FROM student AS T1 JOIN has_pet AS T2 ON T1.stuid  =  T2.stuid JOIN pets AS T3 ON T3.petid  =  T2.petid WHERE T3.pettype  =  'cat')`
- **Predicted:** `SELECT T1.Major ,  T1.Age FROM STUDENT AS T1 JOIN Has_Pet AS T2 ON T1.StuID  =  T2.StuID JOIN Pets AS T3 ON T2.PetID  =  T3.PetID WHERE T3.PetType  !=  'Cat'`
- **Outcome:** wrong_result
- **Labels:** filter, nested_or_set, values_or_literals
- **Why:** official clause mismatch: WHERE; literals gold ['cat'] vs pred ['Cat']; WHERE has 1 conditions, gold 5; nested_select missing

<details><summary>Relevant schema</summary>

```sql
CREATE TABLE Student (
  StuID NUMBER,
  LName TEXT,
  Fname TEXT,
  Age NUMBER,
  Sex TEXT,
  Major NUMBER,
  Advisor NUMBER,
  city_code TEXT,
  PRIMARY KEY (StuID)
);

CREATE TABLE Has_Pet (
  StuID NUMBER,
  PetID NUMBER,
  FOREIGN KEY (StuID) REFERENCES Student(StuID),
  FOREIGN KEY (PetID) REFERENCES Pets(PetID)
);

CREATE TABLE Pets (
  PetID NUMBER,
  PetType TEXT,
  pet_age NUMBER,
  weight NUMBER,
  PRIMARY KEY (PetID)
);
```

</details>

### group_having - dev-0935 (dog_kennels, extra)

- **Question:** Which breed do the most dogs have? Give me the breed name.
- **Gold:** `SELECT T1.breed_name FROM Breeds AS T1 JOIN Dogs AS T2 ON T1.breed_code  =  T2.breed_code GROUP BY T1.breed_name ORDER BY count(*) DESC LIMIT 1`
- **Predicted:** `SELECT T1.breed_name FROM dogs AS T1 JOIN breeds AS T2 ON T1.breed_code  =  T2.breed_code GROUP BY T1.breed_code ORDER BY count(*) DESC LIMIT 1`
- **Outcome:** execution_error (no such column: T1.breed_name)
- **Labels:** schema_linking, unknown_column, column_selection, group_having, execution_failure
- **Why:** no such column: T1.breed_name; columns not in gold ['breed_code']; GROUP BY ['breed_code'] vs gold ['breed_name']

<details><summary>Relevant schema</summary>

```sql
CREATE TABLE Breeds (
  breed_code TEXT,
  breed_name TEXT,
  PRIMARY KEY (breed_code)
);

CREATE TABLE Dogs (
  dog_id NUMBER,
  owner_id NUMBER,
  abandoned_yn TEXT,
  breed_code TEXT,
  size_code TEXT,
  name TEXT,
  age TEXT,
  date_of_birth TIME,
  gender TEXT,
  weight TEXT,
  date_arrived TIME,
  date_adopted TIME,
  date_departed TIME,
  PRIMARY KEY (dog_id),
  FOREIGN KEY (breed_code) REFERENCES Breeds(breed_code)
);
```

</details>

### order_limit - dev-0133 (car_1, hard)

- **Question:** Which model saves the most gasoline? That is to say, have the maximum miles per gallon.
- **Gold:** `SELECT T1.Model FROM CAR_NAMES AS T1 JOIN CARS_DATA AS T2 ON T1.MakeId  =  T2.Id ORDER BY T2.mpg DESC LIMIT 1;`
- **Predicted:** `SELECT Model FROM car_names WHERE MPG  =  (SELECT max(MPG) FROM cars_data)`
- **Outcome:** execution_error (no such column: MPG)
- **Labels:** schema_linking, unknown_column, join, aggregation, filter, order_limit, nested_or_set, execution_failure
- **Why:** no such column: MPG; same tables, different number of joins; aggregates gold {} vs pred {'max': 1}; WHERE has 1 conditions, gold 0; where extra; order_by/limit missing; nested_select extra

<details><summary>Relevant schema</summary>

```sql
CREATE TABLE car_names (
  MakeId NUMBER,
  Model TEXT,
  Make TEXT,
  PRIMARY KEY (MakeId)
);

CREATE TABLE cars_data (
  Id NUMBER,
  MPG TEXT,
  Cylinders NUMBER,
  Edispl NUMBER,
  Horsepower TEXT,
  Weight NUMBER,
  Accelerate NUMBER,
  Year NUMBER,
  PRIMARY KEY (Id),
  FOREIGN KEY (Id) REFERENCES car_names(MakeId)
);
```

</details>

### nested_or_set - dev-0157 (car_1, extra)

- **Question:** For model volvo, how many cylinders does the car with the least accelerate have?
- **Gold:** `SELECT T1.cylinders FROM CARS_DATA AS T1 JOIN CAR_NAMES AS T2 ON T1.Id  =  T2.MakeId WHERE T2.Model  =  'volvo' ORDER BY T1.accelerate ASC LIMIT 1;`
- **Predicted:** `SELECT COUNT(*) FROM cars_data WHERE Model  =  'Volvo' AND Cylinders  =  (SELECT MIN(Cylinders) FROM cars_data WHERE Model  =  'Volvo')`
- **Outcome:** execution_error (no such column: Model)
- **Labels:** schema_linking, unknown_column, table_selection, aggregation, filter, order_limit, nested_or_set, values_or_literals, execution_failure
- **Why:** no such column: Model; tables missing ['car_names'], extra []; aggregates gold {} vs pred {'count': 1, 'min': 1}; literals gold ['1', 'volvo'] vs pred ['Volvo', 'Volvo']; WHERE has 4 conditions, gold 1; order_by/limit missing; nested_select extra

<details><summary>Relevant schema</summary>

```sql
CREATE TABLE car_names (
  MakeId NUMBER,
  Model TEXT,
  Make TEXT,
  PRIMARY KEY (MakeId)
);

CREATE TABLE cars_data (
  Id NUMBER,
  MPG TEXT,
  Cylinders NUMBER,
  Edispl NUMBER,
  Horsepower TEXT,
  Weight NUMBER,
  Accelerate NUMBER,
  Year NUMBER,
  PRIMARY KEY (Id),
  FOREIGN KEY (Id) REFERENCES car_names(MakeId)
);
```

</details>

### values_or_literals - dev-0048 (pets_1, medium)

- **Question:** How much does the youngest dog weigh?
- **Gold:** `SELECT weight FROM pets ORDER BY pet_age LIMIT 1`
- **Predicted:** `SELECT weight FROM Pets WHERE pet_type  =  'Dog' ORDER BY pet_age ASC LIMIT 1`
- **Outcome:** execution_error (no such column: pet_type)
- **Labels:** schema_linking, unknown_column, column_selection, filter, values_or_literals, execution_failure
- **Why:** no such column: pet_type; columns not in gold ['pet_type']; literals gold ['1'] vs pred ['1', 'Dog']; WHERE has 1 conditions, gold 0; where extra

<details><summary>Relevant schema</summary>

```sql
CREATE TABLE Pets (
  PetID NUMBER,
  PetType TEXT,
  pet_age NUMBER,
  weight NUMBER,
  PRIMARY KEY (PetID)
);
```

</details>

### execution_failure - dev-0366 (cre_Doc_Template_Mgt, medium)

- **Question:** What are the paragraph texts for the document with the name 'Customer reviews'?
- **Gold:** `SELECT T1.paragraph_text FROM Paragraphs AS T1 JOIN Documents AS T2 ON T1.document_id  =  T2.document_id WHERE T2.document_name  =  "Customer reviews"`
- **Predicted:** `SELECT Paragraph_Text FROM Paragraphs WHERE Document_Name  =  'Customer reviews'`
- **Outcome:** execution_error (no such column: Document_Name)
- **Labels:** schema_linking, unknown_column, table_selection, execution_failure
- **Why:** no such column: Document_Name; tables missing ['documents'], extra []

<details><summary>Relevant schema</summary>

```sql
CREATE TABLE Documents (
  Document_ID NUMBER,
  Template_ID NUMBER,
  Document_Name TEXT,
  Document_Description TEXT,
  Other_Details TEXT,
  PRIMARY KEY (Document_ID)
);

CREATE TABLE Paragraphs (
  Paragraph_ID NUMBER,
  Document_ID NUMBER,
  Paragraph_Text TEXT,
  Other_Details TEXT,
  PRIMARY KEY (Paragraph_ID),
  FOREIGN KEY (Document_ID) REFERENCES Documents(Document_ID)
);
```

</details>

### empty_result - dev-0084 (pets_1, hard)

- **Question:** What is the last name of the student who has a cat that is 3 years old?
- **Gold:** `SELECT T1.lname FROM student AS T1 JOIN has_pet AS T2 ON T1.stuid  =  T2.stuid JOIN pets AS T3 ON T3.petid  =  T2.petid WHERE T3.pet_age  =  3 AND T3.pettype  =  'cat'`
- **Predicted:** `SELECT T1.Lname FROM Student AS T1 JOIN Has_Pet AS T2 ON T1.StuID  =  T2.StuID JOIN Pets AS T3 ON T2.PetID  =  T3.PetID WHERE T3.PetType  =  'Cat' AND T3.pet_age  =  3`
- **Outcome:** empty_result
- **Labels:** values_or_literals, empty_result
- **Why:** same structure as gold (EM ignores values): wrong values or row order; literals gold ['3', 'cat'] vs pred ['3', 'Cat']

<details><summary>Relevant schema</summary>

```sql
CREATE TABLE Student (
  StuID NUMBER,
  LName TEXT,
  Fname TEXT,
  Age NUMBER,
  Sex TEXT,
  Major NUMBER,
  Advisor NUMBER,
  city_code TEXT,
  PRIMARY KEY (StuID)
);

CREATE TABLE Has_Pet (
  StuID NUMBER,
  PetID NUMBER,
  FOREIGN KEY (StuID) REFERENCES Student(StuID),
  FOREIGN KEY (PetID) REFERENCES Pets(PetID)
);

CREATE TABLE Pets (
  PetID NUMBER,
  PetType TEXT,
  pet_age NUMBER,
  weight NUMBER,
  PRIMARY KEY (PetID)
);
```

</details>

### generation_failure - dev-0039 (concert_singer, medium)

- **Question:** what is the name and nation of the singer who have a song having 'Hey' in its name?
- **Gold:** `SELECT name ,  country FROM singer WHERE song_name LIKE '%Hey%'`
- **Predicted:** `None`
- **Outcome:** no_sql (no ```sql block in the model output)
- **Labels:** generation_failure
- **Why:** no sql

<details><summary>Relevant schema</summary>

```sql
CREATE TABLE singer (
  Singer_ID NUMBER,
  Name TEXT,
  Country TEXT,
  Song_Name TEXT,
  Song_release_year TEXT,
  Age NUMBER,
  Is_male,
  PRIMARY KEY (Singer_ID)
);
```

</details>


## Representative examples: groq_qwen27b_few_shot-bee4e73a84 and gemini_pool_few_shot-a267a38106

Per-question examples for the external API runs (Groq, Gemini) are not published; only their aggregate labels and counts are shared.

