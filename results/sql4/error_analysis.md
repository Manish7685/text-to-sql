# Error analysis: sft_zero_shot-9b5596c524, grpo_zero_shot-bd85d0ad82

Multi-label: a failure can have several labels, so shares can exceed 100%.
Labels from execution errors, the official per-clause comparison (parsed predictions only) and a structural comparison with sqlglot; see `text2sql.eval.taxonomy`.

| Label | sft_zero_shot-9b5596c524 | grpo_zero_shot-bd85d0ad82 |
|---|---|---|
| failures / n | 268 / 1034 | 263 / 1034 |
| schema_linking | 191 (71%) | 174 (66%) |
| unknown_column | 80 (30%) | 69 (26%) |
| unknown_table | 2 (1%) | 0 (0%) |
| column_selection | 122 (46%) | 115 (44%) |
| table_selection | 112 (42%) | 105 (40%) |
| join | 28 (10%) | 27 (10%) |
| aggregation | 48 (18%) | 44 (17%) |
| filter | 89 (33%) | 82 (31%) |
| group_having | 44 (16%) | 37 (14%) |
| order_limit | 35 (13%) | 39 (15%) |
| nested_or_set | 59 (22%) | 62 (24%) |
| values_or_literals | 85 (32%) | 84 (32%) |
| syntax_or_format | 0 (0%) | 1 (0%) |
| execution_failure | 84 (31%) | 73 (28%) |
| empty_result | 40 (15%) | 42 (16%) |
| generation_failure | 0 (0%) | 0 (0%) |
| wrong_database | 0 (0%) | 0 (0%) |
| other | 0 (0%) | 0 (0%) |
| EX right, EM wrong (not a failure) | 86 | 85 |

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


## Representative examples: grpo_zero_shot-bd85d0ad82

### schema_linking - dev-0116 (car_1, hard)

- **Question:** What is the count of the car models produced in the United States?
- **Gold:** `SELECT count(*) FROM MODEL_LIST AS T1 JOIN CAR_MAKERS AS T2 ON T1.Maker  =  T2.Id JOIN COUNTRIES AS T3 ON T2.Country  =  T3.CountryId WHERE T3.CountryName  =  'usa';`
- **Predicted:** `SELECT count(*) FROM car_makers AS T1 JOIN model_list AS T2 ON T1.id = T2.maker JOIN car_names AS T3 ON T3.makeid = T2.modelid JOIN countries AS T4 ON T4.countryid = T1.country WHERE T4.countryname = "United States"`
- **Outcome:** wrong_result
- **Labels:** schema_linking, table_selection, values_or_literals
- **Why:** tables missing [], extra ['car_names']; literals gold ['usa'] vs pred ['United States']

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

### unknown_column - dev-0047 (pets_1, medium)

- **Question:** Find the weight of the youngest dog.
- **Gold:** `SELECT weight FROM pets ORDER BY pet_age LIMIT 1`
- **Predicted:** `SELECT weight FROM Pets WHERE pet_age = (SELECT min(pet_age) FROM pets) AND pet_type = "dog"`
- **Outcome:** execution_error (no such column: pet_type)
- **Labels:** schema_linking, unknown_column, column_selection, aggregation, filter, order_limit, nested_or_set, values_or_literals, execution_failure
- **Why:** no such column: pet_type; aggregates gold {} vs pred {'min': 1}; columns not in gold ['pet_type']; literals gold ['1'] vs pred ['dog']; WHERE has 2 conditions, gold 0; where extra; order_by/limit missing; nested_select extra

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

### column_selection - dev-0755 (world_1, extra)

- **Question:** Which countries have either English or Dutch as an official language?
- **Gold:** `SELECT * FROM country AS T1 JOIN countrylanguage AS T2 ON T1.Code  =  T2.CountryCode WHERE T2.Language  =  "English" AND IsOfficial  =  "T" UNION SELECT * FROM country AS T1 JOIN countrylanguage AS T2 ON T1.Code  =  T2.CountryCode WHERE T2.Language  =  "Dutch" AND IsOfficial  =  "T"`
- **Predicted:** `SELECT T1.Name FROM country AS T1 JOIN countrylanguage AS T2 ON T1.Code = T2.CountryCode WHERE T2.Language = "English" OR T2.Language = "Dutch"`
- **Outcome:** wrong_result
- **Labels:** schema_linking, column_selection, join, filter, nested_or_set
- **Why:** official clause mismatch: SELECT columns, WHERE, INTERSECT/UNION/EXCEPT/nested; same tables, different number of joins; columns not in gold ['name'] (gold uses ['isofficial']); WHERE has 2 conditions, gold 4; set_operation missing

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

### table_selection - dev-0097 (car_1, extra)

- **Question:** Find the model of the car whose weight is below the average weight.
- **Gold:** `SELECT T1.model FROM CAR_NAMES AS T1 JOIN CARS_DATA AS T2 ON T1.MakeId  =  T2.Id WHERE T2.Weight  <  (SELECT avg(Weight) FROM CARS_DATA)`
- **Predicted:** `SELECT T2.Model FROM cars_data AS T1 JOIN model_list AS T2 ON T1.Id = T2.ModelId WHERE T1.Weight < (SELECT avg(Weight) FROM cars_data)`
- **Outcome:** wrong_result
- **Labels:** schema_linking, table_selection
- **Why:** tables missing ['car_names'], extra ['model_list']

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

### join - dev-0063 (pets_1, hard)

- **Question:** Find the id of students who do not have a cat pet.
- **Gold:** `SELECT stuid FROM student EXCEPT SELECT T1.stuid FROM student AS T1 JOIN has_pet AS T2 ON T1.stuid  =  T2.stuid JOIN pets AS T3 ON T3.petid  =  T2.petid WHERE T3.pettype  =  'cat'`
- **Predicted:** `SELECT StuID FROM Student EXCEPT SELECT StuID FROM Has_Pet AS T1 JOIN Pets AS T2 ON T1.PetID = T2.PetID WHERE T2.pet_type = "Cat"`
- **Outcome:** execution_error (no such column: T2.pet_type)
- **Labels:** schema_linking, unknown_column, column_selection, join, values_or_literals, execution_failure
- **Why:** no such column: T2.pet_type; same tables, different number of joins; columns not in gold ['pet_type'] (gold uses ['pettype']); literals gold ['cat'] vs pred ['Cat']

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

### aggregation - dev-0133 (car_1, hard)

- **Question:** Which model saves the most gasoline? That is to say, have the maximum miles per gallon.
- **Gold:** `SELECT T1.Model FROM CAR_NAMES AS T1 JOIN CARS_DATA AS T2 ON T1.MakeId  =  T2.Id ORDER BY T2.mpg DESC LIMIT 1;`
- **Predicted:** `SELECT T2.Model FROM cars_data AS T1 JOIN model_list AS T2 ON T1.Id = T2.ModelId GROUP BY T2.Model ORDER BY SUM(T1.MPG) DESC LIMIT 1`
- **Outcome:** wrong_result
- **Labels:** schema_linking, table_selection, aggregation, group_having, order_limit
- **Why:** official clause mismatch: GROUP BY/HAVING, ORDER BY; tables missing ['car_names'], extra ['model_list']; aggregates gold {} vs pred {'sum': 1}; GROUP BY ['model'] vs gold []; group_by extra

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

### filter - dev-0047 (pets_1, medium)

- **Question:** Find the weight of the youngest dog.
- **Gold:** `SELECT weight FROM pets ORDER BY pet_age LIMIT 1`
- **Predicted:** `SELECT weight FROM Pets WHERE pet_age = (SELECT min(pet_age) FROM pets) AND pet_type = "dog"`
- **Outcome:** execution_error (no such column: pet_type)
- **Labels:** schema_linking, unknown_column, column_selection, aggregation, filter, order_limit, nested_or_set, values_or_literals, execution_failure
- **Why:** no such column: pet_type; aggregates gold {} vs pred {'min': 1}; columns not in gold ['pet_type']; literals gold ['1'] vs pred ['dog']; WHERE has 2 conditions, gold 0; where extra; order_by/limit missing; nested_select extra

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

### group_having - dev-0133 (car_1, hard)

- **Question:** Which model saves the most gasoline? That is to say, have the maximum miles per gallon.
- **Gold:** `SELECT T1.Model FROM CAR_NAMES AS T1 JOIN CARS_DATA AS T2 ON T1.MakeId  =  T2.Id ORDER BY T2.mpg DESC LIMIT 1;`
- **Predicted:** `SELECT T2.Model FROM cars_data AS T1 JOIN model_list AS T2 ON T1.Id = T2.ModelId GROUP BY T2.Model ORDER BY SUM(T1.MPG) DESC LIMIT 1`
- **Outcome:** wrong_result
- **Labels:** schema_linking, table_selection, aggregation, group_having, order_limit
- **Why:** official clause mismatch: GROUP BY/HAVING, ORDER BY; tables missing ['car_names'], extra ['model_list']; aggregates gold {} vs pred {'sum': 1}; GROUP BY ['model'] vs gold []; group_by extra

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

### order_limit - dev-0816 (world_1, medium)

- **Question:** What is the language spoken by the largest percentage of people in each country?
- **Gold:** `SELECT LANGUAGE ,  CountryCode ,  max(Percentage) FROM countrylanguage GROUP BY CountryCode`
- **Predicted:** `SELECT CountryCode , Language FROM countrylanguage ORDER BY Percentage DESC LIMIT 1 GROUP BY CountryCode`
- **Outcome:** execution_error (near "GROUP": syntax error)
- **Labels:** schema_linking, column_selection, aggregation, group_having, order_limit, values_or_literals, execution_failure
- **Why:** official clause mismatch: SELECT columns, GROUP BY/HAVING, ORDER BY; aggregates gold {'max': 1} vs pred {}; SELECT has 2 expressions, gold 3; literals gold [] vs pred ['1']; order_by/limit extra

<details><summary>Relevant schema</summary>

```sql
CREATE TABLE countrylanguage (
  CountryCode TEXT,
  Language TEXT,
  IsOfficial TEXT,
  Percentage NUMBER,
  PRIMARY KEY (CountryCode)
);
```

</details>

### nested_or_set - dev-0065 (pets_1, extra)

- **Question:** Find the first name and age of students who have a dog but do not have a cat as a pet.
- **Gold:** `SELECT T1.fname ,  T1.age FROM student AS T1 JOIN has_pet AS T2 ON T1.stuid  =  T2.stuid JOIN pets AS T3 ON T3.petid  =  T2.petid WHERE T3.pettype  =  'dog' AND T1.stuid NOT IN (SELECT T1.stuid FROM student AS T1 JOIN has_pet AS T2 ON T1.stuid  =  T2.stuid JOIN pets AS T3 ON T3.petid  =  T2.petid WHERE T3.pettype  =  'cat')`
- **Predicted:** `SELECT DISTINCT T1.Fname , T1.age FROM Student AS T1 JOIN Has_Pet AS T2 ON T1.StuID = T2.StuID JOIN Pets AS T3 ON T2.PetID = T3.PetID WHERE T3.pet_type = "Dog" EXCEPT SELECT DISTINCT T1.Fname , T1.age FROM Student AS T1 JOIN Has_Pet AS T2 ON T1.StuID = T2.StuID JOIN Pets AS T3 ON T2.PetID = T3.PetID WHERE T3.pet_type = "Cat"`
- **Outcome:** execution_error (no such column: T3.pet_type)
- **Labels:** schema_linking, unknown_column, column_selection, filter, nested_or_set, values_or_literals, execution_failure
- **Why:** no such column: T3.pet_type; columns not in gold ['pet_type'] (gold uses ['pettype', 'stuid']); literals gold ['cat', 'dog'] vs pred ['Cat', 'Dog']; WHERE has 2 conditions, gold 6; nested_select/set_operation missing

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

### values_or_literals - dev-0113 (car_1, medium)

- **Question:** How many car makers are there in france?
- **Gold:** `SELECT count(*) FROM CAR_MAKERS AS T1 JOIN COUNTRIES AS T2 ON T1.Country  =  T2.CountryId WHERE T2.CountryName  =  'france';`
- **Predicted:** `SELECT count(*) FROM car_makers AS T1 JOIN countries AS T2 ON T1.Country = T2.CountryId WHERE T2.CountryName = "France"`
- **Outcome:** wrong_result
- **Labels:** values_or_literals
- **Why:** same structure as gold (EM ignores values): wrong values or row order; literals gold ['france'] vs pred ['France']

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
```

</details>

### syntax_or_format - dev-0529 (student_transcripts_tracking, extra)

- **Question:** What is the semester which most student registered in? Show both the name and the id.
- **Gold:** `SELECT T1.semester_name ,  T1.semester_id FROM Semesters AS T1 JOIN Student_Enrolment AS T2 ON T1.semester_id  =  T2.semester_id GROUP BY T1.semester_id ORDER BY count(*) DESC LIMIT 1`
- **Predicted:** `SELECT T1.semester_name , T1.semester_id FROM SEMesters AS T1 JOIN STUDENTS AS T2 ON T1.semester_id = T2.date_first_registered YEAR GROUP BY T1.semester_id ORDER BY count(*) DESC LIMIT 1`
- **Outcome:** syntax_error (parse error: Invalid expression / Unexpected token. Line 1, Col: 131.)
- **Labels:** syntax_or_format
- **Why:** syntax_error: parse error: Invalid expression / Unexpected token. Line 1, Col: 131.

<details><summary>Relevant schema</summary>

```sql
CREATE TABLE Semesters (
  semester_id NUMBER,
  semester_name TEXT,
  semester_description TEXT,
  other_details TEXT,
  PRIMARY KEY (semester_id)
);

CREATE TABLE Student_Enrolment (
  student_enrolment_id NUMBER,
  degree_program_id NUMBER,
  semester_id NUMBER,
  student_id NUMBER,
  other_details TEXT,
  PRIMARY KEY (student_enrolment_id),
  FOREIGN KEY (semester_id) REFERENCES Semesters(semester_id)
);
```

</details>

### execution_failure - dev-0787 (world_1, hard)

- **Question:** Return the different names of cities that are in Asia and for which Chinese is the official language.
- **Gold:** `SELECT DISTINCT T3.Name FROM country AS T1 JOIN countrylanguage AS T2 ON T1.Code  =  T2.CountryCode JOIN city AS T3 ON T1.Code  =  T3.CountryCode WHERE T2.IsOfficial  =  'T' AND T2.Language  =  'Chinese' AND T1.Continent  =  "Asia"`
- **Predicted:** `SELECT DISTINCT T1.Name FROM city AS T1 JOIN countrylanguage AS T2 ON T1.Code = T2.CountryCode WHERE T2.Language = "Chinese" AND T1.CountryCode IN (SELECT Code FROM country WHERE Continent = "Asia")`
- **Outcome:** execution_error (no such column: T1.Code)
- **Labels:** schema_linking, unknown_column, column_selection, join, filter, nested_or_set, execution_failure
- **Why:** no such column: T1.Code; same tables, different number of joins; columns not in gold ['code', 'countrycode'] (gold uses ['isofficial']); WHERE has 4 conditions, gold 3; nested_select extra

<details><summary>Relevant schema</summary>

```sql
CREATE TABLE city (
  ID NUMBER,
  Name TEXT,
  CountryCode TEXT,
  District TEXT,
  Population NUMBER,
  PRIMARY KEY (ID),
  FOREIGN KEY (CountryCode) REFERENCES country(Code)
);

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

### empty_result - dev-0302 (cre_Doc_Template_Mgt, medium)

- **Question:** Return the names and template ids for documents that contain the letter w in their description.
- **Gold:** `SELECT document_name ,  template_id FROM Documents WHERE Document_Description LIKE "%w%"`
- **Predicted:** `SELECT T1.document_name , T1.template_id FROM Documents AS T1 JOIN Paragraphs AS T2 ON T1.document_id = T2.document_id WHERE T1.document_description LIKE '%w%'`
- **Outcome:** empty_result
- **Labels:** schema_linking, table_selection, empty_result
- **Why:** tables missing [], extra ['paragraphs']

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
```

</details>
