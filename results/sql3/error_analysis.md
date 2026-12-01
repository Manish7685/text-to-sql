# SQL-2 error analysis

Multi-label: a failure can have several labels, so shares can exceed 100%.
Labels from execution errors, the official per-clause comparison (parsed predictions only) and a structural comparison with sqlglot; see `text2sql.eval.taxonomy`.

| Label | base_zero_shot-0743a346eb | sft_zero_shot-9b5596c524 |
|---|---|---|
| failures / n | 377 / 1034 | 268 / 1034 |
| schema_linking | 312 (83%) | 191 (71%) |
| unknown_column | 170 (45%) | 80 (30%) |
| unknown_table | 3 (1%) | 2 (1%) |
| column_selection | 162 (43%) | 122 (46%) |
| table_selection | 191 (51%) | 112 (42%) |
| join | 43 (11%) | 28 (10%) |
| aggregation | 69 (18%) | 48 (18%) |
| filter | 119 (32%) | 89 (33%) |
| group_having | 76 (20%) | 44 (16%) |
| order_limit | 40 (11%) | 35 (13%) |
| nested_or_set | 94 (25%) | 59 (22%) |
| values_or_literals | 75 (20%) | 85 (32%) |
| syntax_or_format | 0 (0%) | 0 (0%) |
| execution_failure | 179 (47%) | 84 (31%) |
| empty_result | 48 (13%) | 40 (15%) |
| generation_failure | 5 (1%) | 0 (0%) |
| wrong_database | 0 (0%) | 0 (0%) |
| other | 0 (0%) | 0 (0%) |
| EX right, EM wrong (not a failure) | 291 | 86 |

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

## Representative examples: base_zero_shot-0743a346eb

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


## Representative examples: sft_zero_shot-9b5596c524

### schema_linking - dev-0112 (car_1, medium)

- **Question:** How much does the car accelerate that makes amc hornet sportabout (sw)?
- **Gold:** `SELECT T1.Accelerate FROM CARS_DATA AS T1 JOIN CAR_NAMES AS T2 ON T1.Id  =  T2.MakeId WHERE T2.Make  =  'amc hornet sportabout (sw)';`
- **Predicted:** `SELECT T1.Accelerate FROM cars_data AS T1 JOIN car_names AS T2 ON T1.MakeId = T2.MakeId WHERE T2.Maker = "amc" AND T2.Model = "hornet sportabout (sw)"`
- **Outcome:** execution_error (no such column: T2.Maker)
- **Labels:** schema_linking, unknown_column, column_selection, filter, values_or_literals, execution_failure
- **Why:** no such column: T2.Maker; columns not in gold ['maker', 'model'] (gold uses ['make']); literals gold ['amc hornet sportabout (sw)'] vs pred ['amc', 'hornet sportabout (sw)']; WHERE has 2 conditions, gold 1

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

### unknown_column - dev-0049 (pets_1, medium)

- **Question:** Find the maximum weight for each type of pet. List the maximum weight and pet type.
- **Gold:** `SELECT max(weight) ,  petType FROM pets GROUP BY petType`
- **Predicted:** `SELECT pet_type , max(weight) FROM Pets GROUP BY pet_type`
- **Outcome:** execution_error (no such column: pet_type)
- **Labels:** schema_linking, unknown_column, column_selection, group_having, execution_failure
- **Why:** no such column: pet_type; columns not in gold ['pet_type'] (gold uses ['pettype']); GROUP BY ['pet_type'] vs gold ['pettype']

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

### unknown_table - dev-0574 (student_transcripts_tracking, extra)

- **Question:** What is the date and id of the transcript with the least number of results?
- **Gold:** `SELECT T2.transcript_date ,  T1.transcript_id FROM Transcript_Contents AS T1 JOIN Transcripts AS T2 ON T1.transcript_id  =  T2.transcript_id GROUP BY T1.transcript_id ORDER BY count(*) ASC LIMIT 1`
- **Predicted:** `SELECT T1.transcript_date , T1.transcript_id FROM TRANSCRIPT AS T1 JOIN TRANSCRIPT_CONTENTS AS T2 ON T1.transcript_id = T2.transcript_id GROUP BY T1.transcript_id ORDER BY count(*) ASC LIMIT 1`
- **Outcome:** execution_error (no such table: TRANSCRIPT)
- **Labels:** schema_linking, unknown_table, table_selection, execution_failure
- **Why:** no such table: TRANSCRIPT; tables missing ['transcripts'], extra ['transcript']

<details><summary>Relevant schema</summary>

```sql
CREATE TABLE Transcripts (
  transcript_id NUMBER,
  transcript_date TIME,
  other_details TEXT,
  PRIMARY KEY (transcript_id)
);

CREATE TABLE Transcript_Contents (
  student_course_id NUMBER,
  transcript_id NUMBER,
  FOREIGN KEY (transcript_id) REFERENCES Transcripts(transcript_id)
);
```

</details>

### column_selection - dev-0101 (car_1, extra)

- **Question:** Find the make and production time of the cars that were produced in the earliest year?
- **Gold:** `SELECT T2.Make ,  T1.Year FROM CARS_DATA AS T1 JOIN CAR_NAMES AS T2 ON T1.Id  =  T2.MakeId WHERE T1.Year  =  (SELECT min(YEAR) FROM CARS_DATA);`
- **Predicted:** `SELECT T1.Maker , T1.Year FROM car_names AS T1 JOIN cars_data AS T2 ON T1.MakeId = T2.Id ORDER BY T2.Year ASC LIMIT 1`
- **Outcome:** execution_error (no such column: T1.Maker)
- **Labels:** schema_linking, unknown_column, column_selection, aggregation, filter, order_limit, nested_or_set, values_or_literals, execution_failure
- **Why:** no such column: T1.Maker; aggregates gold {'min': 1} vs pred {}; columns not in gold ['maker'] (gold uses ['make']); literals gold [] vs pred ['1']; WHERE has 0 conditions, gold 1; where missing; order_by/limit extra; nested_select missing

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

### table_selection - dev-0171 (car_1, extra)

- **Question:** Which models are lighter than 3500 but not built by the 'Ford Motor Company'?
- **Gold:** `SELECT DISTINCT T1.model FROM MODEL_LIST AS T1 JOIN CAR_NAMES AS T2 ON T1.Model  =  T2.Model JOIN CARS_DATA AS T3 ON T2.MakeId  =  T3.Id JOIN CAR_MAKERS AS T4 ON T1.Maker  =  T4.Id WHERE T3.weight  <  3500 AND T4.FullName != 'Ford Motor Company';`
- **Predicted:** `SELECT T1.Model FROM model_list AS T1 JOIN car_names AS T2 ON T1.Model = T2.Model WHERE T2.Weight < 3500 EXCEPT SELECT T1.Model FROM model_list AS T1 JOIN car_names AS T2 ON T1.Model = T2.Model WHERE T2.Country = 'Ford Motor Company'`
- **Outcome:** execution_error (no such column: T2.Country)
- **Labels:** schema_linking, unknown_column, column_selection, table_selection, nested_or_set, execution_failure
- **Why:** no such column: T2.Country; tables missing ['car_makers', 'cars_data'], extra []; columns not in gold ['country'] (gold uses ['fullname']); set_operation extra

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

### join - dev-0062 (pets_1, extra)

- **Question:** What major is every student who does not own a cat as a pet, and also how old are they?
- **Gold:** `SELECT major ,  age FROM student WHERE stuid NOT IN (SELECT T1.stuid FROM student AS T1 JOIN has_pet AS T2 ON T1.stuid  =  T2.stuid JOIN pets AS T3 ON T3.petid  =  T2.petid WHERE T3.pettype  =  'cat')`
- **Predicted:** `SELECT major , age FROM Student WHERE StuID NOT IN (SELECT StuID FROM Has_Pet WHERE PetID IN (SELECT PetID FROM Pets WHERE PetType = "Cat"))`
- **Outcome:** wrong_result
- **Labels:** schema_linking, column_selection, join, filter, values_or_literals
- **Why:** official clause mismatch: WHERE; same tables, different number of joins; columns not in gold ['petid']; literals gold ['cat'] vs pred ['Cat']; WHERE has 6 conditions, gold 5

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

### aggregation - dev-0043 (concert_singer, hard)

- **Question:** Find the number of concerts happened in the stadium with the highest capacity .
- **Gold:** `select count(*) from concert where stadium_id = (select stadium_id from stadium order by capacity desc limit 1)`
- **Predicted:** `SELECT count(*) FROM stadium WHERE capacity = (SELECT max(capacity) FROM stadium)`
- **Outcome:** wrong_result
- **Labels:** schema_linking, table_selection, aggregation, filter, order_limit
- **Why:** official clause mismatch: WHERE; tables missing ['concert'], extra []; aggregates gold {'count': 1} vs pred {'count': 1, 'max': 1}; order_by/limit missing

<details><summary>Relevant schema</summary>

```sql
CREATE TABLE stadium (
  Stadium_ID NUMBER,
  Location TEXT,
  Name TEXT,
  Capacity NUMBER,
  Highest NUMBER,
  Lowest NUMBER,
  Average NUMBER,
  PRIMARY KEY (Stadium_ID)
);

CREATE TABLE concert (
  concert_ID NUMBER,
  concert_Name TEXT,
  Theme TEXT,
  Stadium_ID TEXT,
  Year TEXT,
  PRIMARY KEY (concert_ID),
  FOREIGN KEY (Stadium_ID) REFERENCES stadium(Stadium_ID)
);
```

</details>

### filter - dev-0921 (dog_kennels, hard)

- **Question:** Find the average age of the dogs who went through treatments.
- **Gold:** `SELECT avg(age) FROM Dogs WHERE dog_id IN ( SELECT dog_id FROM Treatments )`
- **Predicted:** `SELECT avg(age) FROM dogs AS T1 JOIN treatments AS T2 ON T1.dog_id = T2.dog_id`
- **Outcome:** wrong_result
- **Labels:** join, filter, nested_or_set
- **Why:** official clause mismatch: WHERE; same tables, different number of joins; WHERE has 0 conditions, gold 1; where missing; nested_select missing

<details><summary>Relevant schema</summary>

```sql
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
  PRIMARY KEY (dog_id)
);

CREATE TABLE Treatments (
  treatment_id NUMBER,
  dog_id NUMBER,
  professional_id NUMBER,
  treatment_type_code TEXT,
  date_of_treatment TIME,
  cost_of_treatment NUMBER,
  PRIMARY KEY (treatment_id),
  FOREIGN KEY (dog_id) REFERENCES Dogs(dog_id)
);
```

</details>

### group_having - dev-0844 (orchestra, extra)

- **Question:** Show the name of the conductor that has conducted the most number of orchestras.
- **Gold:** `SELECT T1.Name FROM conductor AS T1 JOIN orchestra AS T2 ON T1.Conductor_ID  =  T2.Conductor_ID GROUP BY T2.Conductor_ID ORDER BY COUNT(*) DESC LIMIT 1`
- **Predicted:** `SELECT T1.Name FROM conductor AS T1 JOIN orchestra AS T2 ON T1.Conductor_ID = T2.Conductor_ID GROUP BY T1.Name ORDER BY count(*) DESC LIMIT 1`
- **Outcome:** wrong_result
- **Labels:** group_having
- **Why:** official clause mismatch: GROUP BY/HAVING; GROUP BY ['name'] vs gold ['conductor_id']

<details><summary>Relevant schema</summary>

```sql
CREATE TABLE conductor (
  Conductor_ID NUMBER,
  Name TEXT,
  Age NUMBER,
  Nationality TEXT,
  Year_of_Work NUMBER,
  PRIMARY KEY (Conductor_ID)
);

CREATE TABLE orchestra (
  Orchestra_ID NUMBER,
  Orchestra TEXT,
  Conductor_ID NUMBER,
  Record_Company TEXT,
  Year_of_Founded NUMBER,
  Major_Record_Format TEXT,
  PRIMARY KEY (Orchestra_ID),
  FOREIGN KEY (Conductor_ID) REFERENCES conductor(Conductor_ID)
);
```

</details>

### order_limit - dev-0160 (car_1, hard)

- **Question:** What is the number of cars with a greater accelerate than the one with the most horsepower?
- **Gold:** `SELECT COUNT(*) FROM CARS_DATA WHERE Accelerate  >  ( SELECT Accelerate FROM CARS_DATA ORDER BY Horsepower DESC LIMIT 1 );`
- **Predicted:** `SELECT count(*) FROM cars_data WHERE accelerate > (SELECT max(accelerate) FROM cars_data)`
- **Outcome:** wrong_result
- **Labels:** aggregation, filter, order_limit
- **Why:** official clause mismatch: WHERE; aggregates gold {'count': 1} vs pred {'count': 1, 'max': 1}; order_by/limit missing

<details><summary>Relevant schema</summary>

```sql
CREATE TABLE cars_data (
  Id NUMBER,
  MPG TEXT,
  Cylinders NUMBER,
  Edispl NUMBER,
  Horsepower TEXT,
  Weight NUMBER,
  Accelerate NUMBER,
  Year NUMBER,
  PRIMARY KEY (Id)
);
```

</details>

### nested_or_set - dev-0102 (car_1, extra)

- **Question:** What is the maker of the carr produced in the earliest year and what year was it?
- **Gold:** `SELECT T2.Make ,  T1.Year FROM CARS_DATA AS T1 JOIN CAR_NAMES AS T2 ON T1.Id  =  T2.MakeId WHERE T1.Year  =  (SELECT min(YEAR) FROM CARS_DATA);`
- **Predicted:** `SELECT T1.Maker , T1.Year FROM car_makers AS T1 JOIN cars_data AS T2 ON T1.Id = T2.Id ORDER BY T2.Year LIMIT 1`
- **Outcome:** execution_error (no such column: T1.Year)
- **Labels:** schema_linking, unknown_column, column_selection, table_selection, aggregation, filter, order_limit, nested_or_set, values_or_literals, execution_failure
- **Why:** no such column: T1.Year; tables missing ['car_names'], extra ['car_makers']; aggregates gold {'min': 1} vs pred {}; columns not in gold ['maker'] (gold uses ['make']); literals gold [] vs pred ['1']; WHERE has 0 conditions, gold 1; where missing; order_by/limit extra; nested_select missing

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

### values_or_literals - dev-0058 (pets_1, extra)

- **Question:** What are the first names of every student who has a cat or dog as a pet?
- **Gold:** `SELECT DISTINCT T1.Fname FROM student AS T1 JOIN has_pet AS T2 ON T1.stuid  =  T2.stuid JOIN pets AS T3 ON T3.petid  =  T2.petid WHERE T3.pettype  =  'cat' OR T3.pettype  =  'dog'`
- **Predicted:** `SELECT DISTINCT T1.Fname FROM Student AS T1 JOIN Has_Pet AS T2 ON T1.StuID = T2.StuID JOIN Pets AS T3 ON T2.PetID = T3.PetID WHERE T3.pet_type = "Cat" OR T3.pet_type = "Dog"`
- **Outcome:** execution_error (no such column: T3.pet_type)
- **Labels:** schema_linking, unknown_column, column_selection, values_or_literals, execution_failure
- **Why:** no such column: T3.pet_type; columns not in gold ['pet_type'] (gold uses ['pettype']); literals gold ['cat', 'dog'] vs pred ['Cat', 'Dog']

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

### execution_failure - dev-0761 (world_1, extra)

- **Question:** What is the most populace city that speaks English?
- **Gold:** `SELECT T1.Name ,  T1.Population FROM city AS T1 JOIN countrylanguage AS T2 ON T1.CountryCode  =  T2.CountryCode WHERE T2.Language  =  "English" ORDER BY T1.Population DESC LIMIT 1`
- **Predicted:** `SELECT T1.Name FROM city AS T1 JOIN countrylanguage AS T2 ON T1.Code = T2.CountryCode WHERE T2.Language = "English" ORDER BY T1.Population DESC LIMIT 1`
- **Outcome:** execution_error (no such column: T1.Code)
- **Labels:** schema_linking, unknown_column, column_selection, execution_failure
- **Why:** no such column: T1.Code; SELECT has 1 expressions, gold 2

<details><summary>Relevant schema</summary>

```sql
CREATE TABLE city (
  ID NUMBER,
  Name TEXT,
  CountryCode TEXT,
  District TEXT,
  Population NUMBER,
  PRIMARY KEY (ID)
);

CREATE TABLE countrylanguage (
  CountryCode TEXT,
  Language TEXT,
  IsOfficial TEXT,
  Percentage NUMBER,
  PRIMARY KEY (CountryCode)
);
```

</details>

### empty_result - dev-0182 (flight_2, easy)

- **Question:** Which abbreviation corresponds to Jetblue Airways?
- **Gold:** `SELECT Abbreviation FROM AIRLINES WHERE Airline  =  "JetBlue Airways"`
- **Predicted:** `SELECT Abbreviation FROM airlines WHERE Airline = "Jetblue Airways"`
- **Outcome:** empty_result
- **Labels:** values_or_literals, empty_result
- **Why:** same structure as gold (EM ignores values): wrong values or row order; literals gold ['JetBlue Airways'] vs pred ['Jetblue Airways']

<details><summary>Relevant schema</summary>

```sql
CREATE TABLE airlines (
  uid NUMBER,
  Airline TEXT,
  Abbreviation TEXT,
  Country TEXT,
  PRIMARY KEY (uid)
);
```

</details>
