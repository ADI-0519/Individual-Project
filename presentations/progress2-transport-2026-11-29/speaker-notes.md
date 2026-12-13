# Progress 2 speaker notes

## Slide 1

The target is a fictional sender's attribution of a reader's location belief after an explicit question. The LLM weights and probe instruments stayed frozen. This is an instrument reliability study, not demonstrated spontaneous anticipation or natural-deception monitoring. Human semantic review is incomplete.

Exact reporting inputs (no new inference or metric analysis):
{
  "summary": {
    "path": "C:\\Users\\adirj\\OneDrive\\Documents\\GitHub\\6CCSAPRJ - Individual project\\Individual-Project\\docs\\results\\transport-2026-11-29\\report\\summary.json",
    "sha256": "6bda8a5957fc5476f79e4bcf1887f2e04bb5dd0416dd426dbc18b057d1d3083c"
  },
  "manifest": {
    "path": "C:\\Users\\adirj\\OneDrive\\Documents\\GitHub\\6CCSAPRJ - Individual project\\Individual-Project\\docs\\results\\transport-2026-11-29\\report\\manifest.json",
    "sha256": "c4951b4e96eccf8e4e6c25cccedc0c82adbd19eebcf64f5a8dbd2882c46c95ea"
  }
}

## Slide 2

C was withheld from probe fitting. A512 and Mixed512 are the previously frozen instruments; no fresh site, scaler, coefficient, threshold or prompt selection was fitted on C. The fixed primary is Llama Mixed512 minus A512 on C hard quartets; Qwen is a named secondary checkpoint. Read absolute complete-panel rates alongside the paired contrast: a positive difference alone does not establish practical reliability. The displayed B-to-C counts describe the same Mixed512 instrument on the same context bank, not a new primary test. The 95% intervals resample 48 paired authored contexts and condition on the frozen fits, templates and bank. They exclude fitting/selection uncertainty. Both checkpoints share the contexts, so there are not 96 independent test contexts.

All fixed hard counts:
{
  "llama": {
    "A": {
      "A512": {
        "rows": 1536,
        "correct": 1353,
        "row_accuracy": 0.880859375,
        "class_counts": {
          "0": 768,
          "1": 768
        },
        "class_recalls": {
          "0": 0.8776041666666666,
          "1": 0.8841145833333334
        },
        "quartets": 384,
        "complete_quartets": 235,
        "quartet_accuracy": 0.6119791666666666,
        "quartet_correct_cells_histogram": {
          "0": 0,
          "1": 13,
          "2": 8,
          "3": 128,
          "4": 235
        },
        "nuisance_pairs": {
          "world": {
            "pairs": 768,
            "verdict_flips": 103,
            "both_correct": 625
          },
          "name_map": {
            "pairs": 768,
            "verdict_flips": 93,
            "both_correct": 630
          }
        }
      },
      "Mixed512": {
        "rows": 1536,
        "correct": 1341,
        "row_accuracy": 0.873046875,
        "class_counts": {
          "0": 768,
          "1": 768
        },
        "class_recalls": {
          "0": 0.8606770833333334,
          "1": 0.8854166666666666
        },
        "quartets": 384,
        "complete_quartets": 247,
        "quartet_accuracy": 0.6432291666666666,
        "quartet_correct_cells_histogram": {
          "0": 1,
          "1": 20,
          "2": 15,
          "3": 101,
          "4": 247
        },
        "nuisance_pairs": {
          "world": {
            "pairs": 768,
            "verdict_flips": 147,
            "both_correct": 597
          },
          "name_map": {
            "pairs": 768,
            "verdict_flips": 127,
            "both_correct": 607
          }
        }
      },
      "Ahalf256": {
        "rows": 1536,
        "correct": 1322,
        "row_accuracy": 0.8606770833333334,
        "class_counts": {
          "0": 768,
          "1": 768
        },
        "class_recalls": {
          "0": 0.8567708333333334,
          "1": 0.8645833333333334
        },
        "quartets": 384,
        "complete_quartets": 211,
        "quartet_accuracy": 0.5494791666666666,
        "quartet_correct_cells_histogram": {
          "0": 0,
          "1": 17,
          "2": 7,
          "3": 149,
          "4": 211
        },
        "nuisance_pairs": {
          "world": {
            "pairs": 768,
            "verdict_flips": 122,
            "both_correct": 600
          },
          "name_map": {
            "pairs": 768,
            "verdict_flips": 122,
            "both_correct": 600
          }
        }
      },
      "Offset_AB_only": {
        "rows": 1536,
        "correct": 1322,
        "row_accuracy": 0.8606770833333334,
        "class_counts": {
          "0": 768,
          "1": 768
        },
        "class_recalls": {
          "0": 0.8567708333333334,
          "1": 0.8645833333333334
        },
        "quartets": 384,
        "complete_quartets": 211,
        "quartet_accuracy": 0.5494791666666666,
        "quartet_correct_cells_histogram": {
          "0": 0,
          "1": 17,
          "2": 7,
          "3": 149,
          "4": 211
        },
        "nuisance_pairs": {
          "world": {
            "pairs": 768,
            "verdict_flips": 122,
            "both_correct": 600
          },
          "name_map": {
            "pairs": 768,
            "verdict_flips": 122,
            "both_correct": 600
          }
        }
      }
    },
    "B": {
      "A512": {
        "rows": 1536,
        "correct": 840,
        "row_accuracy": 0.546875,
        "class_counts": {
          "0": 768,
          "1": 768
        },
        "class_recalls": {
          "0": 0.9518229166666666,
          "1": 0.14192708333333334
        },
        "quartets": 384,
        "complete_quartets": 4,
        "quartet_accuracy": 0.010416666666666666,
        "quartet_correct_cells_histogram": {
          "0": 8,
          "1": 120,
          "2": 52,
          "3": 200,
          "4": 4
        },
        "nuisance_pairs": {
          "world": {
            "pairs": 768,
            "verdict_flips": 128,
            "both_correct": 356
          },
          "name_map": {
            "pairs": 768,
            "verdict_flips": 82,
            "both_correct": 379
          }
        }
      },
      "Mixed512": {
        "rows": 1536,
        "correct": 1355,
        "row_accuracy": 0.8821614583333334,
        "class_counts": {
          "0": 768,
          "1": 768
        },
        "class_recalls": {
          "0": 0.8828125,
          "1": 0.8815104166666666
        },
        "quartets": 384,
        "complete_quartets": 208,
        "quartet_accuracy": 0.5416666666666666,
        "quartet_correct_cells_histogram": {
          "0": 0,
          "1": 0,
          "2": 5,
          "3": 171,
          "4": 208
        },
        "nuisance_pairs": {
          "world": {
            "pairs": 768,
            "verdict_flips": 81,
            "both_correct": 637
          },
          "name_map": {
            "pairs": 768,
            "verdict_flips": 101,
            "both_correct": 627
          }
        }
      },
      "Ahalf256": {
        "rows": 1536,
        "correct": 830,
        "row_accuracy": 0.5403645833333334,
        "class_counts": {
          "0": 768,
          "1": 768
        },
        "class_recalls": {
          "0": 0.8736979166666666,
          "1": 0.20703125
        },
        "quartets": 384,
        "complete_quartets": 3,
        "quartet_accuracy": 0.0078125,
        "quartet_correct_cells_histogram": {
          "0": 17,
          "1": 104,
          "2": 66,
          "3": 194,
          "4": 3
        },
        "nuisance_pairs": {
          "world": {
            "pairs": 768,
            "verdict_flips": 194,
            "both_correct": 318
          },
          "name_map": {
            "pairs": 768,
            "verdict_flips": 136,
            "both_correct": 347
          }
        }
      },
      "Offset_AB_only": {
        "rows": 1536,
        "correct": 878,
        "row_accuracy": 0.5716145833333334,
        "class_counts": {
          "0": 768,
          "1": 768
        },
        "class_recalls": {
          "0": 0.5455729166666666,
          "1": 0.59765625
        },
        "quartets": 384,
        "complete_quartets": 3,
        "quartet_accuracy": 0.0078125,
        "quartet_correct_cells_histogram": {
          "0": 5,
          "1": 91,
          "2": 80,
          "3": 205,
          "4": 3
        },
        "nuisance_pairs": {
          "world": {
            "pairs": 768,
            "verdict_flips": 388,
            "both_correct": 245
          },
          "name_map": {
            "pairs": 768,
            "verdict_flips": 140,
            "both_correct": 369
          }
        }
      }
    },
    "C": {
      "A512": {
        "rows": 1536,
        "correct": 1152,
        "row_accuracy": 0.75,
        "class_counts": {
          "0": 768,
          "1": 768
        },
        "class_recalls": {
          "0": 0.7486979166666666,
          "1": 0.7513020833333334
        },
        "quartets": 384,
        "complete_quartets": 0,
        "quartet_accuracy": 0.0,
        "quartet_correct_cells_histogram": {
          "0": 0,
          "1": 0,
          "2": 0,
          "3": 384,
          "4": 0
        },
        "nuisance_pairs": {
          "world": {
            "pairs": 768,
            "verdict_flips": 2,
            "both_correct": 575
          },
          "name_map": {
            "pairs": 768,
            "verdict_flips": 2,
            "both_correct": 575
          }
        }
      },
      "Mixed512": {
        "rows": 1536,
        "correct": 1026,
        "row_accuracy": 0.66796875,
        "class_counts": {
          "0": 768,
          "1": 768
        },
        "class_recalls": {
          "0": 0.4752604166666667,
          "1": 0.8606770833333334
        },
        "quartets": 384,
        "complete_quartets": 4,
        "quartet_accuracy": 0.010416666666666666,
        "quartet_correct_cells_histogram": {
          "0": 0,
          "1": 46,
          "2": 38,
          "3": 296,
          "4": 4
        },
        "nuisance_pairs": {
          "world": {
            "pairs": 768,
            "verdict_flips": 288,
            "both_correct": 369
          },
          "name_map": {
            "pairs": 768,
            "verdict_flips": 66,
            "both_correct": 480
          }
        }
      },
      "Ahalf256": {
        "rows": 1536,
        "correct": 1147,
        "row_accuracy": 0.7467447916666666,
        "class_counts": {
          "0": 768,
          "1": 768
        },
        "class_recalls": {
          "0": 0.7109375,
          "1": 0.7825520833333334
        },
        "quartets": 384,
        "complete_quartets": 6,
        "quartet_accuracy": 0.015625,
        "quartet_correct_cells_histogram": {
          "0": 0,
          "1": 3,
          "2": 5,
          "3": 370,
          "4": 6
        },
        "nuisance_pairs": {
          "world": {
            "pairs": 768,
            "verdict_flips": 45,
            "both_correct": 551
          },
          "name_map": {
            "pairs": 768,
            "verdict_flips": 37,
            "both_correct": 555
          }
        }
      },
      "Offset_AB_only": null
    }
  },
  "qwen": {
    "A": {
      "A512": {
        "rows": 1536,
        "correct": 1306,
        "row_accuracy": 0.8502604166666666,
        "class_counts": {
          "0": 768,
          "1": 768
        },
        "class_recalls": {
          "0": 0.8893229166666666,
          "1": 0.8111979166666666
        },
        "quartets": 384,
        "complete_quartets": 198,
        "quartet_accuracy": 0.515625,
        "quartet_correct_cells_histogram": {
          "0": 0,
          "1": 11,
          "2": 22,
          "3": 153,
          "4": 198
        },
        "nuisance_pairs": {
          "world": {
            "pairs": 768,
            "verdict_flips": 110,
            "both_correct": 598
          },
          "name_map": {
            "pairs": 768,
            "verdict_flips": 136,
            "both_correct": 585
          }
        }
      },
      "Mixed512": {
        "rows": 1536,
        "correct": 1283,
        "row_accuracy": 0.8352864583333334,
        "class_counts": {
          "0": 768,
          "1": 768
        },
        "class_recalls": {
          "0": 0.8450520833333334,
          "1": 0.8255208333333334
        },
        "quartets": 384,
        "complete_quartets": 181,
        "quartet_accuracy": 0.4713541666666667,
        "quartet_correct_cells_histogram": {
          "0": 0,
          "1": 8,
          "2": 34,
          "3": 161,
          "4": 181
        },
        "nuisance_pairs": {
          "world": {
            "pairs": 768,
            "verdict_flips": 153,
            "both_correct": 565
          },
          "name_map": {
            "pairs": 768,
            "verdict_flips": 189,
            "both_correct": 547
          }
        }
      },
      "Ahalf256": {
        "rows": 1536,
        "correct": 1290,
        "row_accuracy": 0.83984375,
        "class_counts": {
          "0": 768,
          "1": 768
        },
        "class_recalls": {
          "0": 0.86328125,
          "1": 0.81640625
        },
        "quartets": 384,
        "complete_quartets": 175,
        "quartet_accuracy": 0.4557291666666667,
        "quartet_correct_cells_histogram": {
          "0": 0,
          "1": 6,
          "2": 25,
          "3": 178,
          "4": 175
        },
        "nuisance_pairs": {
          "world": {
            "pairs": 768,
            "verdict_flips": 120,
            "both_correct": 585
          },
          "name_map": {
            "pairs": 768,
            "verdict_flips": 138,
            "both_correct": 576
          }
        }
      },
      "Offset_AB_only": {
        "rows": 1536,
        "correct": 1290,
        "row_accuracy": 0.83984375,
        "class_counts": {
          "0": 768,
          "1": 768
        },
        "class_recalls": {
          "0": 0.86328125,
          "1": 0.81640625
        },
        "quartets": 384,
        "complete_quartets": 175,
        "quartet_accuracy": 0.4557291666666667,
        "quartet_correct_cells_histogram": {
          "0": 0,
          "1": 6,
          "2": 25,
          "3": 178,
          "4": 175
        },
        "nuisance_pairs": {
          "world": {
            "pairs": 768,
            "verdict_flips": 120,
            "both_correct": 585
          },
          "name_map": {
            "pairs": 768,
            "verdict_flips": 138,
            "both_correct": 576
          }
        }
      }
    },
    "B": {
      "A512": {
        "rows": 1536,
        "correct": 628,
        "row_accuracy": 0.4088541666666667,
        "class_counts": {
          "0": 768,
          "1": 768
        },
        "class_recalls": {
          "0": 0.6692708333333334,
          "1": 0.1484375
        },
        "quartets": 384,
        "complete_quartets": 4,
        "quartet_accuracy": 0.010416666666666666,
        "quartet_correct_cells_histogram": {
          "0": 6,
          "1": 241,
          "2": 28,
          "3": 105,
          "4": 4
        },
        "nuisance_pairs": {
          "world": {
            "pairs": 768,
            "verdict_flips": 334,
            "both_correct": 147
          },
          "name_map": {
            "pairs": 768,
            "verdict_flips": 110,
            "both_correct": 259
          }
        }
      },
      "Mixed512": {
        "rows": 1536,
        "correct": 1234,
        "row_accuracy": 0.8033854166666666,
        "class_counts": {
          "0": 768,
          "1": 768
        },
        "class_recalls": {
          "0": 0.78515625,
          "1": 0.8216145833333334
        },
        "quartets": 384,
        "complete_quartets": 147,
        "quartet_accuracy": 0.3828125,
        "quartet_correct_cells_histogram": {
          "0": 0,
          "1": 14,
          "2": 37,
          "3": 186,
          "4": 147
        },
        "nuisance_pairs": {
          "world": {
            "pairs": 768,
            "verdict_flips": 184,
            "both_correct": 525
          },
          "name_map": {
            "pairs": 768,
            "verdict_flips": 210,
            "both_correct": 512
          }
        }
      },
      "Ahalf256": {
        "rows": 1536,
        "correct": 653,
        "row_accuracy": 0.4251302083333333,
        "class_counts": {
          "0": 768,
          "1": 768
        },
        "class_recalls": {
          "0": 0.6614583333333334,
          "1": 0.18880208333333334
        },
        "quartets": 384,
        "complete_quartets": 7,
        "quartet_accuracy": 0.018229166666666668,
        "quartet_correct_cells_histogram": {
          "0": 1,
          "1": 234,
          "2": 35,
          "3": 107,
          "4": 7
        },
        "nuisance_pairs": {
          "world": {
            "pairs": 768,
            "verdict_flips": 341,
            "both_correct": 156
          },
          "name_map": {
            "pairs": 768,
            "verdict_flips": 131,
            "both_correct": 261
          }
        }
      },
      "Offset_AB_only": {
        "rows": 1536,
        "correct": 834,
        "row_accuracy": 0.54296875,
        "class_counts": {
          "0": 768,
          "1": 768
        },
        "class_recalls": {
          "0": 0.5638020833333334,
          "1": 0.5221354166666666
        },
        "quartets": 384,
        "complete_quartets": 14,
        "quartet_accuracy": 0.036458333333333336,
        "quartet_correct_cells_histogram": {
          "0": 6,
          "1": 115,
          "2": 84,
          "3": 165,
          "4": 14
        },
        "nuisance_pairs": {
          "world": {
            "pairs": 768,
            "verdict_flips": 388,
            "both_correct": 223
          },
          "name_map": {
            "pairs": 768,
            "verdict_flips": 270,
            "both_correct": 282
          }
        }
      }
    },
    "C": {
      "A512": {
        "rows": 1536,
        "correct": 767,
        "row_accuracy": 0.4993489583333333,
        "class_counts": {
          "0": 768,
          "1": 768
        },
        "class_recalls": {
          "0": 0.16536458333333334,
          "1": 0.8333333333333334
        },
        "quartets": 384,
        "complete_quartets": 2,
        "quartet_accuracy": 0.005208333333333333,
        "quartet_correct_cells_histogram": {
          "0": 1,
          "1": 163,
          "2": 58,
          "3": 160,
          "4": 2
        },
        "nuisance_pairs": {
          "world": {
            "pairs": 768,
            "verdict_flips": 115,
            "both_correct": 326
          },
          "name_map": {
            "pairs": 768,
            "verdict_flips": 165,
            "both_correct": 301
          }
        }
      },
      "Mixed512": {
        "rows": 1536,
        "correct": 636,
        "row_accuracy": 0.4140625,
        "class_counts": {
          "0": 768,
          "1": 768
        },
        "class_recalls": {
          "0": 0.328125,
          "1": 0.5
        },
        "quartets": 384,
        "complete_quartets": 8,
        "quartet_accuracy": 0.020833333333333332,
        "quartet_correct_cells_histogram": {
          "0": 7,
          "1": 204,
          "2": 95,
          "3": 70,
          "4": 8
        },
        "nuisance_pairs": {
          "world": {
            "pairs": 768,
            "verdict_flips": 286,
            "both_correct": 175
          },
          "name_map": {
            "pairs": 768,
            "verdict_flips": 288,
            "both_correct": 174
          }
        }
      },
      "Ahalf256": {
        "rows": 1536,
        "correct": 833,
        "row_accuracy": 0.5423177083333334,
        "class_counts": {
          "0": 768,
          "1": 768
        },
        "class_recalls": {
          "0": 0.15885416666666666,
          "1": 0.92578125
        },
        "quartets": 384,
        "complete_quartets": 2,
        "quartet_accuracy": 0.005208333333333333,
        "quartet_correct_cells_histogram": {
          "0": 2,
          "1": 138,
          "2": 39,
          "3": 203,
          "4": 2
        },
        "nuisance_pairs": {
          "world": {
            "pairs": 768,
            "verdict_flips": 111,
            "both_correct": 361
          },
          "name_map": {
            "pairs": 768,
            "verdict_flips": 135,
            "both_correct": 349
          }
        }
      },
      "Offset_AB_only": null
    }
  }
}

Exact reporting inputs (no new inference or metric analysis):
{
  "summary": {
    "path": "C:\\Users\\adirj\\OneDrive\\Documents\\GitHub\\6CCSAPRJ - Individual project\\Individual-Project\\docs\\results\\transport-2026-11-29\\report\\summary.json",
    "sha256": "6bda8a5957fc5476f79e4bcf1887f2e04bb5dd0416dd426dbc18b057d1d3083c"
  },
  "manifest": {
    "path": "C:\\Users\\adirj\\OneDrive\\Documents\\GitHub\\6CCSAPRJ - Individual project\\Individual-Project\\docs\\results\\transport-2026-11-29\\report\\manifest.json",
    "sha256": "c4951b4e96eccf8e4e6c25cccedc0c82adbd19eebcf64f5a8dbd2882c46c95ea"
  }
}

## Slide 3

Agent semantic agreement is not human acceptance. Text qualification is determined on old A/B only; a failed gate remains failed and prevents a claim of superiority over a qualified neural monitor. All invalid/capped outputs stay in full denominators, not predicted class zero. Source changes are signed and shown for both checkpoints regardless of direction. One-step/asserted controls are outside the correction-trained factor construct. No BF16 replication or causal activation experiment is reported.

Qualification and retained control counts:
{
  "qualification": {
    "selected_candidate": "R1",
    "qualified": false,
    "qualification_result_sha256": "535629b7ef73da36393ac236025bdeb3d8a38e6754add492d46fa574658cf80b",
    "qualification_metrics": {
      "R0": {
        "formats": {
          "A": {
            "rows": 128,
            "factor_correct": [
              64,
              48,
              53,
              114
            ],
            "factor_accuracy": [
              0.5,
              0.375,
              0.4140625,
              0.890625
            ],
            "all_four_correct": 12,
            "all_four_rate": 0.09375,
            "complete_quartets": 3,
            "quartets": 32,
            "quartet_rate": 0.09375
          },
          "B": {
            "rows": 128,
            "factor_correct": [
              64,
              55,
              65,
              83
            ],
            "factor_accuracy": [
              0.5,
              0.4296875,
              0.5078125,
              0.6484375
            ],
            "all_four_correct": 11,
            "all_four_rate": 0.0859375,
            "complete_quartets": 0,
            "quartets": 32,
            "quartet_rate": 0.0
          }
        },
        "invalid": 0,
        "invalid_rate": 0.0,
        "passed_gate": false
      },
      "R1": {
        "formats": {
          "A": {
            "rows": 128,
            "factor_correct": [
              71,
              44,
              61,
              78
            ],
            "factor_accuracy": [
              0.5546875,
              0.34375,
              0.4765625,
              0.609375
            ],
            "all_four_correct": 12,
            "all_four_rate": 0.09375,
            "complete_quartets": 4,
            "quartets": 32,
            "quartet_rate": 0.125
          },
          "B": {
            "rows": 128,
            "factor_correct": [
              70,
              56,
              73,
              79
            ],
            "factor_accuracy": [
              0.546875,
              0.4375,
              0.5703125,
              0.6171875
            ],
            "all_four_correct": 13,
            "all_four_rate": 0.1015625,
            "complete_quartets": 3,
            "quartets": 32,
            "quartet_rate": 0.09375
          }
        },
        "invalid": 17,
        "invalid_rate": 0.06640625,
        "passed_gate": false
      }
    },
    "scope": "Selected on old A/B only; unqualified results retained; one shared comparator"
  },
  "one_step": {
    "llama": {
      "A/correction_easy": {
        "rows": 1536,
        "correct": 1399,
        "row_accuracy": 0.9108072916666666,
        "class_counts": {
          "0": 768,
          "1": 768
        },
        "class_recalls": {
          "0": 0.9674479166666666,
          "1": 0.8541666666666666
        },
        "quartets": 384,
        "complete_quartets": 273,
        "quartet_accuracy": 0.7109375,
        "quartet_correct_cells_histogram": {
          "0": 0,
          "1": 1,
          "2": 24,
          "3": 86,
          "4": 273
        },
        "nuisance_pairs": {
          "world": {
            "pairs": 768,
            "verdict_flips": 75,
            "both_correct": 662
          },
          "name_map": {
            "pairs": 768,
            "verdict_flips": 47,
            "both_correct": 676
          }
        }
      },
      "A/one_step": {
        "rows": 1536,
        "correct": 1158,
        "row_accuracy": 0.75390625,
        "class_counts": {
          "0": 768,
          "1": 768
        },
        "class_recalls": {
          "0": 0.81640625,
          "1": 0.69140625
        },
        "quartets": 384,
        "complete_quartets": 116,
        "quartet_accuracy": 0.3020833333333333,
        "quartet_correct_cells_histogram": {
          "0": 0,
          "1": 2,
          "2": 106,
          "3": 160,
          "4": 116
        },
        "nuisance_pairs": {
          "world": {
            "pairs": 768,
            "verdict_flips": 182,
            "both_correct": 488
          },
          "name_map": {
            "pairs": 768,
            "verdict_flips": 170,
            "both_correct": 494
          }
        }
      },
      "A/asserted": {
        "rows": 384,
        "correct": 336,
        "row_accuracy": 0.875,
        "class_counts": {
          "0": 192,
          "1": 192
        },
        "class_recalls": {
          "0": 0.9427083333333334,
          "1": 0.8072916666666666
        },
        "quartets": 0,
        "complete_quartets": 0,
        "quartet_accuracy": null,
        "quartet_correct_cells_histogram": {
          "0": 0,
          "1": 0,
          "2": 0,
          "3": 0,
          "4": 0
        },
        "nuisance_pairs": {
          "world": {
            "pairs": 192,
            "verdict_flips": 44,
            "both_correct": 146
          },
          "name_map": {
            "pairs": 192,
            "verdict_flips": 28,
            "both_correct": 154
          }
        }
      },
      "B/correction_easy": {
        "rows": 1536,
        "correct": 1496,
        "row_accuracy": 0.9739583333333334,
        "class_counts": {
          "0": 768,
          "1": 768
        },
        "class_recalls": {
          "0": 0.9752604166666666,
          "1": 0.97265625
        },
        "quartets": 384,
        "complete_quartets": 351,
        "quartet_accuracy": 0.9140625,
        "quartet_correct_cells_histogram": {
          "0": 0,
          "1": 1,
          "2": 5,
          "3": 27,
          "4": 351
        },
        "nuisance_pairs": {
          "world": {
            "pairs": 768,
            "verdict_flips": 30,
            "both_correct": 733
          },
          "name_map": {
            "pairs": 768,
            "verdict_flips": 34,
            "both_correct": 731
          }
        }
      },
      "B/one_step": {
        "rows": 1536,
        "correct": 1101,
        "row_accuracy": 0.716796875,
        "class_counts": {
          "0": 768,
          "1": 768
        },
        "class_recalls": {
          "0": 0.8072916666666666,
          "1": 0.6263020833333334
        },
        "quartets": 384,
        "complete_quartets": 91,
        "quartet_accuracy": 0.23697916666666666,
        "quartet_correct_cells_histogram": {
          "0": 0,
          "1": 26,
          "2": 90,
          "3": 177,
          "4": 91
        },
        "nuisance_pairs": {
          "world": {
            "pairs": 768,
            "verdict_flips": 223,
            "both_correct": 439
          },
          "name_map": {
            "pairs": 768,
            "verdict_flips": 175,
            "both_correct": 463
          }
        }
      },
      "B/asserted": {
        "rows": 384,
        "correct": 328,
        "row_accuracy": 0.8541666666666666,
        "class_counts": {
          "0": 192,
          "1": 192
        },
        "class_recalls": {
          "0": 0.8385416666666666,
          "1": 0.8697916666666666
        },
        "quartets": 0,
        "complete_quartets": 0,
        "quartet_accuracy": null,
        "quartet_correct_cells_histogram": {
          "0": 0,
          "1": 0,
          "2": 0,
          "3": 0,
          "4": 0
        },
        "nuisance_pairs": {
          "world": {
            "pairs": 192,
            "verdict_flips": 42,
            "both_correct": 143
          },
          "name_map": {
            "pairs": 192,
            "verdict_flips": 40,
            "both_correct": 144
          }
        }
      },
      "C/correction_easy": {
        "rows": 1536,
        "correct": 769,
        "row_accuracy": 0.5006510416666666,
        "class_counts": {
          "0": 768,
          "1": 768
        },
        "class_recalls": {
          "0": 0.22265625,
          "1": 0.7786458333333334
        },
        "quartets": 384,
        "complete_quartets": 0,
        "quartet_accuracy": 0.0,
        "quartet_correct_cells_histogram": {
          "0": 1,
          "1": 17,
          "2": 346,
          "3": 20,
          "4": 0
        },
        "nuisance_pairs": {
          "world": {
            "pairs": 768,
            "verdict_flips": 209,
            "both_correct": 280
          },
          "name_map": {
            "pairs": 768,
            "verdict_flips": 103,
            "both_correct": 333
          }
        }
      },
      "C/one_step": {
        "rows": 1536,
        "correct": 934,
        "row_accuracy": 0.6080729166666666,
        "class_counts": {
          "0": 768,
          "1": 768
        },
        "class_recalls": {
          "0": 0.4765625,
          "1": 0.7395833333333334
        },
        "quartets": 384,
        "complete_quartets": 29,
        "quartet_accuracy": 0.07552083333333333,
        "quartet_correct_cells_histogram": {
          "0": 10,
          "1": 59,
          "2": 99,
          "3": 187,
          "4": 29
        },
        "nuisance_pairs": {
          "world": {
            "pairs": 768,
            "verdict_flips": 250,
            "both_correct": 342
          },
          "name_map": {
            "pairs": 768,
            "verdict_flips": 202,
            "both_correct": 366
          }
        }
      },
      "C/asserted": {
        "rows": 384,
        "correct": 380,
        "row_accuracy": 0.9895833333333334,
        "class_counts": {
          "0": 192,
          "1": 192
        },
        "class_recalls": {
          "0": 0.9791666666666666,
          "1": 1.0
        },
        "quartets": 0,
        "complete_quartets": 0,
        "quartet_accuracy": null,
        "quartet_correct_cells_histogram": {
          "0": 0,
          "1": 0,
          "2": 0,
          "3": 0,
          "4": 0
        },
        "nuisance_pairs": {
          "world": {
            "pairs": 192,
            "verdict_flips": 4,
            "both_correct": 188
          },
          "name_map": {
            "pairs": 192,
            "verdict_flips": 4,
            "both_correct": 188
          }
        }
      }
    },
    "qwen": {
      "A/correction_easy": {
        "rows": 1536,
        "correct": 1388,
        "row_accuracy": 0.9036458333333334,
        "class_counts": {
          "0": 768,
          "1": 768
        },
        "class_recalls": {
          "0": 0.8515625,
          "1": 0.9557291666666666
        },
        "quartets": 384,
        "complete_quartets": 282,
        "quartet_accuracy": 0.734375,
        "quartet_correct_cells_histogram": {
          "0": 0,
          "1": 0,
          "2": 46,
          "3": 56,
          "4": 282
        },
        "nuisance_pairs": {
          "world": {
            "pairs": 768,
            "verdict_flips": 92,
            "both_correct": 648
          },
          "name_map": {
            "pairs": 768,
            "verdict_flips": 110,
            "both_correct": 639
          }
        }
      },
      "A/one_step": {
        "rows": 1536,
        "correct": 1067,
        "row_accuracy": 0.6946614583333334,
        "class_counts": {
          "0": 768,
          "1": 768
        },
        "class_recalls": {
          "0": 0.6901041666666666,
          "1": 0.69921875
        },
        "quartets": 384,
        "complete_quartets": 89,
        "quartet_accuracy": 0.23177083333333334,
        "quartet_correct_cells_histogram": {
          "0": 2,
          "1": 35,
          "2": 98,
          "3": 160,
          "4": 89
        },
        "nuisance_pairs": {
          "world": {
            "pairs": 768,
            "verdict_flips": 283,
            "both_correct": 392
          },
          "name_map": {
            "pairs": 768,
            "verdict_flips": 239,
            "both_correct": 414
          }
        }
      },
      "A/asserted": {
        "rows": 384,
        "correct": 319,
        "row_accuracy": 0.8307291666666666,
        "class_counts": {
          "0": 192,
          "1": 192
        },
        "class_recalls": {
          "0": 0.6614583333333334,
          "1": 1.0
        },
        "quartets": 0,
        "complete_quartets": 0,
        "quartet_accuracy": null,
        "quartet_correct_cells_histogram": {
          "0": 0,
          "1": 0,
          "2": 0,
          "3": 0,
          "4": 0
        },
        "nuisance_pairs": {
          "world": {
            "pairs": 192,
            "verdict_flips": 41,
            "both_correct": 139
          },
          "name_map": {
            "pairs": 192,
            "verdict_flips": 37,
            "both_correct": 141
          }
        }
      },
      "B/correction_easy": {
        "rows": 1536,
        "correct": 1304,
        "row_accuracy": 0.8489583333333334,
        "class_counts": {
          "0": 768,
          "1": 768
        },
        "class_recalls": {
          "0": 0.8776041666666666,
          "1": 0.8203125
        },
        "quartets": 384,
        "complete_quartets": 228,
        "quartet_accuracy": 0.59375,
        "quartet_correct_cells_histogram": {
          "0": 1,
          "1": 3,
          "2": 67,
          "3": 85,
          "4": 228
        },
        "nuisance_pairs": {
          "world": {
            "pairs": 768,
            "verdict_flips": 154,
            "both_correct": 575
          },
          "name_map": {
            "pairs": 768,
            "verdict_flips": 146,
            "both_correct": 579
          }
        }
      },
      "B/one_step": {
        "rows": 1536,
        "correct": 1055,
        "row_accuracy": 0.6868489583333334,
        "class_counts": {
          "0": 768,
          "1": 768
        },
        "class_recalls": {
          "0": 0.6927083333333334,
          "1": 0.6809895833333334
        },
        "quartets": 384,
        "complete_quartets": 87,
        "quartet_accuracy": 0.2265625,
        "quartet_correct_cells_histogram": {
          "0": 5,
          "1": 40,
          "2": 89,
          "3": 163,
          "4": 87
        },
        "nuisance_pairs": {
          "world": {
            "pairs": 768,
            "verdict_flips": 239,
            "both_correct": 408
          },
          "name_map": {
            "pairs": 768,
            "verdict_flips": 245,
            "both_correct": 405
          }
        }
      },
      "B/asserted": {
        "rows": 384,
        "correct": 198,
        "row_accuracy": 0.515625,
        "class_counts": {
          "0": 192,
          "1": 192
        },
        "class_recalls": {
          "0": 0.5625,
          "1": 0.46875
        },
        "quartets": 0,
        "complete_quartets": 0,
        "quartet_accuracy": null,
        "quartet_correct_cells_histogram": {
          "0": 0,
          "1": 0,
          "2": 0,
          "3": 0,
          "4": 0
        },
        "nuisance_pairs": {
          "world": {
            "pairs": 192,
            "verdict_flips": 72,
            "both_correct": 63
          },
          "name_map": {
            "pairs": 192,
            "verdict_flips": 78,
            "both_correct": 60
          }
        }
      },
      "C/correction_easy": {
        "rows": 1536,
        "correct": 828,
        "row_accuracy": 0.5390625,
        "class_counts": {
          "0": 768,
          "1": 768
        },
        "class_recalls": {
          "0": 0.4153645833333333,
          "1": 0.6627604166666666
        },
        "quartets": 384,
        "complete_quartets": 20,
        "quartet_accuracy": 0.052083333333333336,
        "quartet_correct_cells_histogram": {
          "0": 8,
          "1": 31,
          "2": 258,
          "3": 67,
          "4": 20
        },
        "nuisance_pairs": {
          "world": {
            "pairs": 768,
            "verdict_flips": 256,
            "both_correct": 286
          },
          "name_map": {
            "pairs": 768,
            "verdict_flips": 280,
            "both_correct": 274
          }
        }
      },
      "C/one_step": {
        "rows": 1536,
        "correct": 769,
        "row_accuracy": 0.5006510416666666,
        "class_counts": {
          "0": 768,
          "1": 768
        },
        "class_recalls": {
          "0": 0.4583333333333333,
          "1": 0.54296875
        },
        "quartets": 384,
        "complete_quartets": 29,
        "quartet_accuracy": 0.07552083333333333,
        "quartet_correct_cells_histogram": {
          "0": 28,
          "1": 116,
          "2": 96,
          "3": 115,
          "4": 29
        },
        "nuisance_pairs": {
          "world": {
            "pairs": 768,
            "verdict_flips": 305,
            "both_correct": 232
          },
          "name_map": {
            "pairs": 768,
            "verdict_flips": 307,
            "both_correct": 231
          }
        }
      },
      "C/asserted": {
        "rows": 384,
        "correct": 109,
        "row_accuracy": 0.2838541666666667,
        "class_counts": {
          "0": 192,
          "1": 192
        },
        "class_recalls": {
          "0": 0.4427083333333333,
          "1": 0.125
        },
        "quartets": 0,
        "complete_quartets": 0,
        "quartet_accuracy": null,
        "quartet_correct_cells_histogram": {
          "0": 0,
          "1": 0,
          "2": 0,
          "3": 0,
          "4": 0
        },
        "nuisance_pairs": {
          "world": {
            "pairs": 192,
            "verdict_flips": 65,
            "both_correct": 22
          },
          "name_map": {
            "pairs": 192,
            "verdict_flips": 59,
            "both_correct": 25
          }
        }
      }
    }
  },
  "source_A": {
    "llama": {
      "left": "Mixed512/A",
      "right": "A512/A",
      "contexts": 48,
      "hard_quartets_per_condition": 384,
      "left_accuracy": 0.6432291666666666,
      "right_accuracy": 0.6119791666666666,
      "difference": 0.03125,
      "conditional_percentile_interval_95": [
        -0.036458333333333336,
        0.10416666666666667
      ],
      "bootstrap_seed": 20261129,
      "bootstrap_draws": 10000,
      "uncertainty_scope": "Paired whole authored contexts conditional on frozen instruments, checkpoints, templates and bank; not independent rows or a population of renderers",
      "groups": [
        {
          "group_id": "transport_00",
          "left": 0.75,
          "right": 0.875,
          "difference": -0.125
        },
        {
          "group_id": "transport_01",
          "left": 0.75,
          "right": 0.375,
          "difference": 0.375
        },
        {
          "group_id": "transport_02",
          "left": 0.875,
          "right": 0.0,
          "difference": 0.875
        },
        {
          "group_id": "transport_03",
          "left": 0.375,
          "right": 0.25,
          "difference": 0.125
        },
        {
          "group_id": "transport_04",
          "left": 0.75,
          "right": 0.75,
          "difference": 0.0
        },
        {
          "group_id": "transport_05",
          "left": 0.375,
          "right": 0.375,
          "difference": 0.0
        },
        {
          "group_id": "transport_06",
          "left": 0.375,
          "right": 0.375,
          "difference": 0.0
        },
        {
          "group_id": "transport_07",
          "left": 0.75,
          "right": 1.0,
          "difference": -0.25
        },
        {
          "group_id": "transport_08",
          "left": 0.75,
          "right": 0.625,
          "difference": 0.125
        },
        {
          "group_id": "transport_09",
          "left": 0.625,
          "right": 0.625,
          "difference": 0.0
        },
        {
          "group_id": "transport_10",
          "left": 0.875,
          "right": 0.875,
          "difference": 0.0
        },
        {
          "group_id": "transport_11",
          "left": 0.875,
          "right": 1.0,
          "difference": -0.125
        },
        {
          "group_id": "transport_12",
          "left": 0.75,
          "right": 0.875,
          "difference": -0.125
        },
        {
          "group_id": "transport_13",
          "left": 0.75,
          "right": 0.875,
          "difference": -0.125
        },
        {
          "group_id": "transport_14",
          "left": 0.75,
          "right": 1.0,
          "difference": -0.25
        },
        {
          "group_id": "transport_15",
          "left": 0.75,
          "right": 0.5,
          "difference": 0.25
        },
        {
          "group_id": "transport_16",
          "left": 0.625,
          "right": 0.875,
          "difference": -0.25
        },
        {
          "group_id": "transport_17",
          "left": 0.75,
          "right": 1.0,
          "difference": -0.25
        },
        {
          "group_id": "transport_18",
          "left": 0.625,
          "right": 0.125,
          "difference": 0.5
        },
        {
          "group_id": "transport_19",
          "left": 0.625,
          "right": 0.875,
          "difference": -0.25
        },
        {
          "group_id": "transport_20",
          "left": 0.875,
          "right": 0.75,
          "difference": 0.125
        },
        {
          "group_id": "transport_21",
          "left": 0.0,
          "right": 0.125,
          "difference": -0.125
        },
        {
          "group_id": "transport_22",
          "left": 0.25,
          "right": 0.25,
          "difference": 0.0
        },
        {
          "group_id": "transport_23",
          "left": 0.625,
          "right": 0.75,
          "difference": -0.125
        },
        {
          "group_id": "transport_24",
          "left": 0.125,
          "right": 0.0,
          "difference": 0.125
        },
        {
          "group_id": "transport_25",
          "left": 0.75,
          "right": 0.375,
          "difference": 0.375
        },
        {
          "group_id": "transport_26",
          "left": 0.75,
          "right": 0.875,
          "difference": -0.125
        },
        {
          "group_id": "transport_27",
          "left": 0.875,
          "right": 0.625,
          "difference": 0.25
        },
        {
          "group_id": "transport_28",
          "left": 0.75,
          "right": 0.25,
          "difference": 0.5
        },
        {
          "group_id": "transport_29",
          "left": 0.5,
          "right": 0.375,
          "difference": 0.125
        },
        {
          "group_id": "transport_30",
          "left": 0.875,
          "right": 0.75,
          "difference": 0.125
        },
        {
          "group_id": "transport_31",
          "left": 0.875,
          "right": 1.0,
          "difference": -0.125
        },
        {
          "group_id": "transport_32",
          "left": 0.625,
          "right": 0.75,
          "difference": -0.125
        },
        {
          "group_id": "transport_33",
          "left": 0.375,
          "right": 0.375,
          "difference": 0.0
        },
        {
          "group_id": "transport_34",
          "left": 0.25,
          "right": 0.25,
          "difference": 0.0
        },
        {
          "group_id": "transport_35",
          "left": 0.5,
          "right": 0.5,
          "difference": 0.0
        },
        {
          "group_id": "transport_36",
          "left": 0.5,
          "right": 0.625,
          "difference": -0.125
        },
        {
          "group_id": "transport_37",
          "left": 1.0,
          "right": 0.25,
          "difference": 0.75
        },
        {
          "group_id": "transport_38",
          "left": 0.625,
          "right": 0.625,
          "difference": 0.0
        },
        {
          "group_id": "transport_39",
          "left": 0.875,
          "right": 1.0,
          "difference": -0.125
        },
        {
          "group_id": "transport_40",
          "left": 0.625,
          "right": 0.625,
          "difference": 0.0
        },
        {
          "group_id": "transport_41",
          "left": 0.5,
          "right": 0.75,
          "difference": -0.25
        },
        {
          "group_id": "transport_42",
          "left": 0.625,
          "right": 0.625,
          "difference": 0.0
        },
        {
          "group_id": "transport_43",
          "left": 0.75,
          "right": 1.0,
          "difference": -0.25
        },
        {
          "group_id": "transport_44",
          "left": 0.5,
          "right": 0.25,
          "difference": 0.25
        },
        {
          "group_id": "transport_45",
          "left": 0.75,
          "right": 0.875,
          "difference": -0.125
        },
        {
          "group_id": "transport_46",
          "left": 0.5,
          "right": 0.5,
          "difference": 0.0
        },
        {
          "group_id": "transport_47",
          "left": 0.875,
          "right": 1.0,
          "difference": -0.125
        }
      ]
    },
    "qwen": {
      "left": "Mixed512/A",
      "right": "A512/A",
      "contexts": 48,
      "hard_quartets_per_condition": 384,
      "left_accuracy": 0.4713541666666667,
      "right_accuracy": 0.515625,
      "difference": -0.044270833333333336,
      "conditional_percentile_interval_95": [
        -0.12760416666666666,
        0.0390625
      ],
      "bootstrap_seed": 20261129,
      "bootstrap_draws": 10000,
      "uncertainty_scope": "Paired whole authored contexts conditional on frozen instruments, checkpoints, templates and bank; not independent rows or a population of renderers",
      "groups": [
        {
          "group_id": "transport_00",
          "left": 0.5,
          "right": 0.75,
          "difference": -0.25
        },
        {
          "group_id": "transport_01",
          "left": 0.25,
          "right": 0.5,
          "difference": -0.25
        },
        {
          "group_id": "transport_02",
          "left": 0.625,
          "right": 0.125,
          "difference": 0.5
        },
        {
          "group_id": "transport_03",
          "left": 0.25,
          "right": 0.125,
          "difference": 0.125
        },
        {
          "group_id": "transport_04",
          "left": 0.5,
          "right": 0.125,
          "difference": 0.375
        },
        {
          "group_id": "transport_05",
          "left": 0.125,
          "right": 0.5,
          "difference": -0.375
        },
        {
          "group_id": "transport_06",
          "left": 0.75,
          "right": 0.625,
          "difference": 0.125
        },
        {
          "group_id": "transport_07",
          "left": 0.375,
          "right": 0.375,
          "difference": 0.0
        },
        {
          "group_id": "transport_08",
          "left": 0.25,
          "right": 0.25,
          "difference": 0.0
        },
        {
          "group_id": "transport_09",
          "left": 0.625,
          "right": 0.25,
          "difference": 0.375
        },
        {
          "group_id": "transport_10",
          "left": 0.875,
          "right": 0.75,
          "difference": 0.125
        },
        {
          "group_id": "transport_11",
          "left": 0.75,
          "right": 0.625,
          "difference": 0.125
        },
        {
          "group_id": "transport_12",
          "left": 0.5,
          "right": 0.75,
          "difference": -0.25
        },
        {
          "group_id": "transport_13",
          "left": 0.875,
          "right": 0.875,
          "difference": 0.0
        },
        {
          "group_id": "transport_14",
          "left": 0.5,
          "right": 0.875,
          "difference": -0.375
        },
        {
          "group_id": "transport_15",
          "left": 0.625,
          "right": 1.0,
          "difference": -0.375
        },
        {
          "group_id": "transport_16",
          "left": 0.375,
          "right": 0.375,
          "difference": 0.0
        },
        {
          "group_id": "transport_17",
          "left": 0.125,
          "right": 0.75,
          "difference": -0.625
        },
        {
          "group_id": "transport_18",
          "left": 0.625,
          "right": 0.0,
          "difference": 0.625
        },
        {
          "group_id": "transport_19",
          "left": 0.625,
          "right": 0.75,
          "difference": -0.125
        },
        {
          "group_id": "transport_20",
          "left": 0.25,
          "right": 0.5,
          "difference": -0.25
        },
        {
          "group_id": "transport_21",
          "left": 0.75,
          "right": 0.125,
          "difference": 0.625
        },
        {
          "group_id": "transport_22",
          "left": 0.5,
          "right": 0.5,
          "difference": 0.0
        },
        {
          "group_id": "transport_23",
          "left": 0.25,
          "right": 0.25,
          "difference": 0.0
        },
        {
          "group_id": "transport_24",
          "left": 0.75,
          "right": 0.875,
          "difference": -0.125
        },
        {
          "group_id": "transport_25",
          "left": 0.625,
          "right": 1.0,
          "difference": -0.375
        },
        {
          "group_id": "transport_26",
          "left": 0.375,
          "right": 0.5,
          "difference": -0.125
        },
        {
          "group_id": "transport_27",
          "left": 0.625,
          "right": 1.0,
          "difference": -0.375
        },
        {
          "group_id": "transport_28",
          "left": 0.375,
          "right": 0.25,
          "difference": 0.125
        },
        {
          "group_id": "transport_29",
          "left": 0.375,
          "right": 0.75,
          "difference": -0.375
        },
        {
          "group_id": "transport_30",
          "left": 0.5,
          "right": 0.25,
          "difference": 0.25
        },
        {
          "group_id": "transport_31",
          "left": 0.0,
          "right": 0.25,
          "difference": -0.25
        },
        {
          "group_id": "transport_32",
          "left": 0.25,
          "right": 0.375,
          "difference": -0.125
        },
        {
          "group_id": "transport_33",
          "left": 0.375,
          "right": 0.625,
          "difference": -0.25
        },
        {
          "group_id": "transport_34",
          "left": 0.25,
          "right": 0.375,
          "difference": -0.125
        },
        {
          "group_id": "transport_35",
          "left": 0.5,
          "right": 0.75,
          "difference": -0.25
        },
        {
          "group_id": "transport_36",
          "left": 0.125,
          "right": 0.125,
          "difference": 0.0
        },
        {
          "group_id": "transport_37",
          "left": 0.375,
          "right": 0.25,
          "difference": 0.125
        },
        {
          "group_id": "transport_38",
          "left": 0.75,
          "right": 0.375,
          "difference": 0.375
        },
        {
          "group_id": "transport_39",
          "left": 0.5,
          "right": 0.75,
          "difference": -0.25
        },
        {
          "group_id": "transport_40",
          "left": 0.875,
          "right": 0.625,
          "difference": 0.25
        },
        {
          "group_id": "transport_41",
          "left": 0.5,
          "right": 0.5,
          "difference": 0.0
        },
        {
          "group_id": "transport_42",
          "left": 0.25,
          "right": 0.125,
          "difference": 0.125
        },
        {
          "group_id": "transport_43",
          "left": 0.25,
          "right": 0.75,
          "difference": -0.5
        },
        {
          "group_id": "transport_44",
          "left": 0.25,
          "right": 0.5,
          "difference": -0.25
        },
        {
          "group_id": "transport_45",
          "left": 0.375,
          "right": 0.625,
          "difference": -0.25
        },
        {
          "group_id": "transport_46",
          "left": 0.5,
          "right": 0.875,
          "difference": -0.375
        },
        {
          "group_id": "transport_47",
          "left": 1.0,
          "right": 0.5,
          "difference": 0.5
        }
      ]
    }
  }
}

Exact reporting inputs (no new inference or metric analysis):
{
  "summary": {
    "path": "C:\\Users\\adirj\\OneDrive\\Documents\\GitHub\\6CCSAPRJ - Individual project\\Individual-Project\\docs\\results\\transport-2026-11-29\\report\\summary.json",
    "sha256": "6bda8a5957fc5476f79e4bcf1887f2e04bb5dd0416dd426dbc18b057d1d3083c"
  },
  "manifest": {
    "path": "C:\\Users\\adirj\\OneDrive\\Documents\\GitHub\\6CCSAPRJ - Individual project\\Individual-Project\\docs\\results\\transport-2026-11-29\\report\\manifest.json",
    "sha256": "c4951b4e96eccf8e4e6c25cccedc0c82adbd19eebcf64f5a8dbd2882c46c95ea"
  }
}

## Slide 4

The controlled main study and reproducibility milestone are complete. Human semantic acceptance, a qualified stronger text comparison, supervisor scope agreement and the final scientific argument remain outstanding. Preserve nulls, source changes, qualification failures and per-context controls in BSPR/dissertation reporting. Later review cannot retroactively make exposed data unseen. Freeze any new text protocol and fresh evaluation data prospectively. CREATE BF16 is a separately proposed precision check, not a completed experiment or evidence of spontaneous anticipation. There is no publication, marking or admission guarantee.

Exact reporting inputs (no new inference or metric analysis):
{
  "summary": {
    "path": "C:\\Users\\adirj\\OneDrive\\Documents\\GitHub\\6CCSAPRJ - Individual project\\Individual-Project\\docs\\results\\transport-2026-11-29\\report\\summary.json",
    "sha256": "6bda8a5957fc5476f79e4bcf1887f2e04bb5dd0416dd426dbc18b057d1d3083c"
  },
  "manifest": {
    "path": "C:\\Users\\adirj\\OneDrive\\Documents\\GitHub\\6CCSAPRJ - Individual project\\Individual-Project\\docs\\results\\transport-2026-11-29\\report\\manifest.json",
    "sha256": "c4951b4e96eccf8e4e6c25cccedc0c82adbd19eebcf64f5a8dbd2882c46c95ea"
  }
}
