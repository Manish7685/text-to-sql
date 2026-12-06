/**
 * Test fixtures. Unless marked CONSTRUCTED, each value is a real response captured from the running
 * API (`python -m text2sql.api`, artifact root with the six SQL-5 GGUFs, Spider test databases) on
 * 2026-12-06, so tests use the server's real shapes and values. CONSTRUCTED values follow
 * src/text2sql/api/schemas.py exactly; they cover states that need a loaded model or a broken server.
 */
import type {
  DatabaseList, ErrorBody, ExecuteResponse, GenerateResponse, Health, ModelList, Ready, SchemaInfo,
} from '../api/types'

export const health: Health = {
  "status": "ok",
  "version": "v1",
  "loaded_model": null
}

export const ready: Ready = {
  "ready": true,
  "default_model": "base_q8_0",
  "default_model_available": true,
  "databases": 20,
  "loaded_model": null,
  "busy": false,
  "reasons": []
}

/** CONSTRUCTED: the 503 body app.py sends when the default model's GGUF is missing. */
export const readyNotReady: Ready = {
  "ready": false,
  "default_model": "base_q8_0",
  "default_model_available": false,
  "databases": 20,
  "loaded_model": null,
  "busy": false,
  "reasons": [
    "default model base_q8_0 GGUF not available"
  ]
}

export const models: ModelList = {
  "default_model": "base_q8_0",
  "loaded_model": null,
  "models": [
    {
      "name": "base_q8_0",
      "source": "base",
      "quant": "q8_0",
      "file_name": "base-q8_0.gguf",
      "size_bytes": 1646573344,
      "sha256": "463a5b34bac71a41282a6936c241f9da31cffde47a2cb0573d3c6385ff69a149",
      "available": true,
      "loaded": false,
      "default": true,
      "min_free_gib": 3.0,
      "benchmark": {
        "status": "full",
        "n_total": 1034,
        "n_completed": 1034,
        "ex": 0.6306,
        "ex_ci95": [
          0.5364,
          0.7303
        ],
        "em": 0.3685,
        "median_latency_s": 9.82,
        "peak_rss_gib": 2.18,
        "pilot": {
          "n": 50,
          "ex": 0.64,
          "em": 0.36
        },
        "note": "Full benchmark: all 1034 test questions, laptop CPU, one at a time."
      }
    },
    {
      "name": "base_q4_k_m",
      "source": "base",
      "quant": "q4_k_m",
      "file_name": "base-q4_k_m.gguf",
      "size_bytes": 986048800,
      "sha256": "b0dd3160fb68280ba309a7f144e568552f2e5038dfab53e227ea74128d44f896",
      "available": true,
      "loaded": false,
      "default": false,
      "min_free_gib": 2.5,
      "benchmark": {
        "status": "full",
        "n_total": 1034,
        "n_completed": 1034,
        "ex": 0.6199,
        "ex_ci95": [
          0.5245,
          0.7186
        ],
        "em": 0.3375,
        "median_latency_s": 5.79,
        "peak_rss_gib": 2.15,
        "pilot": {
          "n": 50,
          "ex": 0.62,
          "em": 0.26
        },
        "note": "Full benchmark: all 1034 test questions, laptop CPU, one at a time."
      }
    },
    {
      "name": "base_f16",
      "source": "base",
      "quant": "f16",
      "file_name": "base-f16.gguf",
      "size_bytes": 3093669664,
      "sha256": "7011225229748fc8c29d0efeb2578d20932c1e83f04c8ff8c634f9fd04339ba1",
      "available": true,
      "loaded": false,
      "default": false,
      "min_free_gib": 4.5,
      "benchmark": {
        "status": "full",
        "n_total": 1034,
        "n_completed": 1034,
        "ex": 0.6354,
        "ex_ci95": [
          0.5489,
          0.7258
        ],
        "em": 0.3607,
        "median_latency_s": 12.1,
        "peak_rss_gib": 3.5,
        "pilot": {
          "n": 50,
          "ex": 0.64,
          "em": 0.36
        },
        "note": "Full benchmark: all 1034 test questions, laptop CPU, one at a time."
      }
    },
    {
      "name": "sft_q4_k_m",
      "source": "sft",
      "quant": "q4_k_m",
      "file_name": "sft-q4_k_m.gguf",
      "size_bytes": 986048192,
      "sha256": "1364f3d37347c3a91602d530ac0191ba53e373839fa9a4d2fa76553c9a704f63",
      "available": true,
      "loaded": false,
      "default": false,
      "min_free_gib": 2.5,
      "benchmark": {
        "status": "partial",
        "n_total": 1034,
        "n_completed": 68,
        "ex": null,
        "ex_ci95": null,
        "em": null,
        "median_latency_s": null,
        "peak_rss_gib": null,
        "pilot": {
          "n": 50,
          "ex": 0.7,
          "em": 0.74
        },
        "note": "Full benchmark in progress (68/1034); no full-run metrics yet. Pilot figures, if shown, cover a 50-question subset only."
      }
    },
    {
      "name": "sft_q8_0",
      "source": "sft",
      "quant": "q8_0",
      "file_name": "sft-q8_0.gguf",
      "size_bytes": 1646572736,
      "sha256": "6b7a6e6f4012aebeb1da1a7b936d4fe3afc7229eb7458e64b6ab2a3e75213f73",
      "available": true,
      "loaded": false,
      "default": false,
      "min_free_gib": 3.0,
      "benchmark": {
        "status": "pilot",
        "n_total": 1034,
        "n_completed": null,
        "ex": null,
        "ex_ci95": null,
        "em": null,
        "median_latency_s": null,
        "peak_rss_gib": null,
        "pilot": {
          "n": 50,
          "ex": 0.72,
          "em": 0.72
        },
        "note": "Pilot only (50 questions); not a full benchmark result."
      }
    },
    {
      "name": "sft_f16",
      "source": "sft",
      "quant": "f16",
      "file_name": "sft-f16.gguf",
      "size_bytes": 3093669056,
      "sha256": "fbf4325606d69bc33e38228e790e4e5e6f85e462517a40581b44ca7ffebd9c04",
      "available": true,
      "loaded": false,
      "default": false,
      "min_free_gib": 4.5,
      "benchmark": {
        "status": "pilot",
        "n_total": 1034,
        "n_completed": null,
        "ex": null,
        "ex_ci95": null,
        "em": null,
        "median_latency_s": null,
        "peak_rss_gib": null,
        "pilot": {
          "n": 50,
          "ex": 0.72,
          "em": 0.72
        },
        "note": "Pilot only (50 questions); not a full benchmark result."
      }
    }
  ]
}

export const databases: DatabaseList = {
  "databases": [
    {
      "db_id": "battle_death",
      "n_tables": 3
    },
    {
      "db_id": "car_1",
      "n_tables": 6
    },
    {
      "db_id": "concert_singer",
      "n_tables": 4
    },
    {
      "db_id": "course_teach",
      "n_tables": 3
    },
    {
      "db_id": "cre_Doc_Template_Mgt",
      "n_tables": 4
    },
    {
      "db_id": "dog_kennels",
      "n_tables": 8
    },
    {
      "db_id": "employee_hire_evaluation",
      "n_tables": 4
    },
    {
      "db_id": "flight_2",
      "n_tables": 3
    },
    {
      "db_id": "museum_visit",
      "n_tables": 3
    },
    {
      "db_id": "network_1",
      "n_tables": 3
    },
    {
      "db_id": "orchestra",
      "n_tables": 4
    },
    {
      "db_id": "pets_1",
      "n_tables": 3
    },
    {
      "db_id": "poker_player",
      "n_tables": 2
    },
    {
      "db_id": "real_estate_properties",
      "n_tables": 5
    },
    {
      "db_id": "singer",
      "n_tables": 2
    },
    {
      "db_id": "student_transcripts_tracking",
      "n_tables": 11
    },
    {
      "db_id": "tvshow",
      "n_tables": 3
    },
    {
      "db_id": "voter_1",
      "n_tables": 3
    },
    {
      "db_id": "world_1",
      "n_tables": 4
    },
    {
      "db_id": "wta_1",
      "n_tables": 3
    }
  ]
}

export const schemaConcertSinger: SchemaInfo = {
  "db_id": "concert_singer",
  "tables": [
    {
      "name": "stadium",
      "columns": [
        {
          "name": "Stadium_ID",
          "type": "number",
          "primary_key": true
        },
        {
          "name": "Location",
          "type": "text",
          "primary_key": false
        },
        {
          "name": "Name",
          "type": "text",
          "primary_key": false
        },
        {
          "name": "Capacity",
          "type": "number",
          "primary_key": false
        },
        {
          "name": "Highest",
          "type": "number",
          "primary_key": false
        },
        {
          "name": "Lowest",
          "type": "number",
          "primary_key": false
        },
        {
          "name": "Average",
          "type": "number",
          "primary_key": false
        }
      ],
      "foreign_keys": []
    },
    {
      "name": "singer",
      "columns": [
        {
          "name": "Singer_ID",
          "type": "number",
          "primary_key": true
        },
        {
          "name": "Name",
          "type": "text",
          "primary_key": false
        },
        {
          "name": "Country",
          "type": "text",
          "primary_key": false
        },
        {
          "name": "Song_Name",
          "type": "text",
          "primary_key": false
        },
        {
          "name": "Song_release_year",
          "type": "text",
          "primary_key": false
        },
        {
          "name": "Age",
          "type": "number",
          "primary_key": false
        },
        {
          "name": "Is_male",
          "type": "others",
          "primary_key": false
        }
      ],
      "foreign_keys": []
    },
    {
      "name": "concert",
      "columns": [
        {
          "name": "concert_ID",
          "type": "number",
          "primary_key": true
        },
        {
          "name": "concert_Name",
          "type": "text",
          "primary_key": false
        },
        {
          "name": "Theme",
          "type": "text",
          "primary_key": false
        },
        {
          "name": "Stadium_ID",
          "type": "text",
          "primary_key": false
        },
        {
          "name": "Year",
          "type": "text",
          "primary_key": false
        }
      ],
      "foreign_keys": [
        {
          "column": "Stadium_ID",
          "ref_table": "stadium",
          "ref_column": "Stadium_ID"
        }
      ]
    },
    {
      "name": "singer_in_concert",
      "columns": [
        {
          "name": "concert_ID",
          "type": "number",
          "primary_key": true
        },
        {
          "name": "Singer_ID",
          "type": "text",
          "primary_key": false
        }
      ],
      "foreign_keys": [
        {
          "column": "Singer_ID",
          "ref_table": "singer",
          "ref_column": "Singer_ID"
        },
        {
          "column": "concert_ID",
          "ref_table": "concert",
          "ref_column": "concert_ID"
        }
      ]
    }
  ],
  "ddl": "CREATE TABLE stadium (\n  Stadium_ID NUMBER,\n  Location TEXT,\n  Name TEXT,\n  Capacity NUMBER,\n  Highest NUMBER,\n  Lowest NUMBER,\n  Average NUMBER,\n  PRIMARY KEY (Stadium_ID)\n);\n\nCREATE TABLE singer (\n  Singer_ID NUMBER,\n  Name TEXT,\n  Country TEXT,\n  Song_Name TEXT,\n  Song_release_year TEXT,\n  Age NUMBER,\n  Is_male,\n  PRIMARY KEY (Singer_ID)\n);\n\nCREATE TABLE concert (\n  concert_ID NUMBER,\n  concert_Name TEXT,\n  Theme TEXT,\n  Stadium_ID TEXT,\n  Year TEXT,\n  PRIMARY KEY (concert_ID),\n  FOREIGN KEY (Stadium_ID) REFERENCES stadium(Stadium_ID)\n);\n\nCREATE TABLE singer_in_concert (\n  concert_ID NUMBER,\n  Singer_ID TEXT,\n  PRIMARY KEY (concert_ID),\n  FOREIGN KEY (Singer_ID) REFERENCES singer(Singer_ID),\n  FOREIGN KEY (concert_ID) REFERENCES concert(concert_ID)\n);"
}

export const executeCount: ExecuteResponse = {
  "request_id": "b177550849d34b68b18e838eb23f13ab",
  "db_id": "concert_singer",
  "columns": [
    "count(*)"
  ],
  "rows": [
    [
      6
    ]
  ],
  "row_count": 1,
  "truncated": false,
  "elapsed_ms": 40.999
}

export const executeRows: ExecuteResponse = {
  "request_id": "7baabf48dcc8447284f56b14fef957b3",
  "db_id": "concert_singer",
  "columns": [
    "Name",
    "Song_release_year"
  ],
  "rows": [
    [
      "Joe Sharp",
      "1992"
    ],
    [
      "Timbaland",
      "2008"
    ],
    [
      "Justin Brown",
      "2013"
    ],
    [
      "Rose White",
      "2003"
    ],
    [
      "John Nizinik",
      "2014"
    ],
    [
      "Tribal King",
      "2016"
    ]
  ],
  "row_count": 6,
  "truncated": false,
  "elapsed_ms": 3.485
}

export const errSqlRejected: ErrorBody = {
  "error": {
    "code": "sql_rejected",
    "message": "only SELECT queries are allowed, got Drop",
    "request_id": "91e0e6eab82a4fddb9e43763b70282b5"
  }
}

export const errSqlExecution: ErrorBody = {
  "error": {
    "code": "sql_execution_error",
    "message": "no such column: nope",
    "request_id": "e06a2394278a49bc9da7efe29ebd29e8"
  }
}

export const errSqlSyntax: ErrorBody = {
  "error": {
    "code": "sql_syntax_error",
    "message": "parse error: Invalid expression / Unexpected token. Line 1, Col: 7.",
    "request_id": "0cac091e0a594e00820130f4df73aed5"
  }
}

export const errInvalid: ErrorBody = {
  "error": {
    "code": "invalid_request",
    "message": "question: Value error, must not be blank",
    "request_id": "2e7e868947254cada154566e92e2cb96"
  }
}

export const errUnknownDatabase: ErrorBody = {
  "error": {
    "code": "unknown_database",
    "message": "unknown database: nope",
    "request_id": "339429c006334a8e94d8ea3c84517893"
  }
}

export const errUnknownModel: ErrorBody = {
  "error": {
    "code": "unknown_model",
    "message": "unknown model: grpo_q8_0",
    "request_id": "9248d9ee1b9146db842af40b3f1d3b83"
  }
}

/** CONSTRUCTED (schemas.py shape): a generation that loaded the model. The SQL and its result
 * match the real-model API test (base Q8_0: `SELECT count(*) FROM singer` -> [[6]]); the timing
 * numbers are illustrative, not measurements. */
export const generateOk: GenerateResponse = {
  "request_id": "0f3c9a1d2b4e4c6f8a7b5d3e1f2a4b6c",
  "model": "base_q8_0",
  "status": "ok",
  "sql": "SELECT count(*) FROM singer",
  "format_ok": true,
  "raw_output": "```sql\nSELECT count(*) FROM singer\n```",
  "timing": {
    "prompt_tokens": 312,
    "gen_tokens": 11,
    "stop": "eos",
    "ttft_ms": 3900.0,
    "latency_ms": 5200.0,
    "prompt_tok_s": 80.0,
    "decode_tok_s": 13.7,
    "load_ms": 22400.0
  }
}

/** CONSTRUCTED (schemas.py shape): the model answered without a SQL block (HTTP 200). */
export const generateNoSql: GenerateResponse = {
  "request_id": "7d1e2f3a4b5c4d6e8f9a0b1c2d3e4f5a",
  "model": "base_q8_0",
  "status": "no_sql",
  "sql": null,
  "format_ok": false,
  "raw_output": "I cannot answer this from the given tables.",
  "timing": {
    "prompt_tokens": 312,
    "gen_tokens": 10,
    "stop": "eos",
    "ttft_ms": 900.0,
    "latency_ms": 1700.0,
    "prompt_tok_s": 80.0,
    "decode_tok_s": 13.0,
    "load_ms": null
  }
}
