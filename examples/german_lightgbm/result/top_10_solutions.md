# SOGAR Actionable Recourse Optimization Results

**Dataset**: german (1000 x 40)

**Target**: GoodCustomer (0 = 700, 1 = 300)

**Train size**: 900 (90.0%)

**Test size**: 100 (10.0%)

**Train accuracy**: 0.9344

**Test accuracy**: 0.6900

**Train predicted=1**: 321

**Test predicted=1**: 39

**Actions**: 97,417

**Model**: lightgbm

**Fold**: 1 from 10

## STREED Parameters

| Parameter | Value |
|-----------|-------|
| Task | recourse-gpu |
| Max Depth | 3 |
| Max Nodes | 7 |
| Min Leaf Node Size | 10 |
| Train File | lightgbm/f1/train_instances_predicted_1_streed.csv |
| Test File | lightgbm/f1/test_instances_predicted_1_streed.csv |
| Train Dataset Size | 321 instances × 91 features |
| Test Dataset Size | 39 instances × 91 features |
| Cache Size | 35,070,120 entries (97,417 actions × 360 instances) |
| Cache Memory | ~67 MiB |

**Generated**: 2026-11-10 10:06:54

---

## Summary (Top 10 Solutions)

- **Solve Time**: 5.00 seconds
- **Solutions Found**: 10 (showing top 10 from 320 total)


## Optimization Solutions (Top 10 by Train Invalidity)

Solutions are ordered by train invalidity score (cost + flip failure).

<a id="solution-0" name="solution-0"></a>
**Solution 0**

[↑](#rankings)

**Metrics:**

- **Depth**: 3
- **Nodes**: 7
- **Total Train Cost**: 0.1250
- **Total Train Flip Failure**: 0.0280
- **Total Train Invalidity**: 0.1531 (Cost + Flip Failure)
- **Total Test Cost**: 0.1299
- **Total Test Flip Failure**: 0.1795
- **Total Test Invalidity**: 0.3094 (Cost + Flip Failure)

**Tree Visualization:**

```
🔀 Feature 43: LoanAmount_LTE_7179.4
├── 🔀 Feature 1: Age_LTE_30
│   ├── 🔀 Feature 68: YearsAtCurrentJob:>=4
│   │   ├── 🎯 Action 58741: LoanAmount -2500 AND SavingsAccountBalance:>=500 → 1 AND HasGuarantor → 1
│   │   │       train c=0.1036, f=0.0909, n=11
│   │   │       test  c=0.1089, f=0.7500, n=4
│   │   └── 🎯 Action 88946: PurposeOfLoan:Electronics → 1 AND CriticalAccountOrLoansElsewhere → 1 AND OtherLoansAtBank → 0
│   │           train c=0.2889, f=0.0000, n=15
│   │           test  c=0.2900, f=0.5000, n=2
│   └── 🔀 Feature 53: NumberOfOtherLoansAtBank_LTE_1
│       ├── 🎯 Action 19721: LoanDuration -2 AND LoanAmount -5000 AND PurposeOfLoan:UsedCar → 1
│       │       train c=0.1808, f=0.0833, n=12
│       │       test  c=0.3398, f=0.0000, n=2
│       └── 🎯 Action 67093: LoanAmount -5000 AND PurposeOfLoan:UsedCar → 1 AND HasGuarantor → 1
│               train c=0.1912, f=0.0000, n=12
│               test  c=0.2082, f=0.0000, n=2
└── 🔀 Feature 24: LoanDuration_LTE_28
    ├── 🔀 Feature 76: MultipleLiableIndividuals
    │   ├── 🎯 Action 25050: LoanDuration -6 AND LoanAmount -500 AND PurposeOfLoan:UsedCar → 1
    │   │       train c=0.1083, f=0.0385, n=52
    │   │       test  c=0.1027, f=0.1538, n=13
    │   └── 🎯 Action 25129: LoanDuration -6 AND LoanAmount -1000 AND CriticalAccountOrLoansElsewhere → 1
    │           train c=0.2900, f=0.1000, n=10
    └── 🔀 Feature 80: CriticalAccountOrLoansElsewhere
        ├── 🎯 Action 92484: PurposeOfLoan:UsedCar → 1 AND NoCurrentLoan → 0 AND HasGuarantor → 1
        │       train c=0.1006, f=0.0166, n=181
        │       test  c=0.1011, f=0.0000, n=15
        └── 🎯 Action 34429: LoanAmount +500 AND PurposeOfLoan:UsedCar → 1 AND OtherLoansAtBank → 0
                train c=0.1240, f=0.0357, n=28
                test  c=0.1011, f=1.0000, n=1
```

**Graphical Tree:**

![Tree Diagram](plots/tree_solution_0.png)

---

<a id="solution-1" name="solution-1"></a>
**Solution 1**

[↑](#rankings)

**Metrics:**

- **Depth**: 3
- **Nodes**: 7
- **Total Train Cost**: 0.1224
- **Total Train Flip Failure**: 0.0312
- **Total Train Invalidity**: 0.1535 (Cost + Flip Failure)
- **Total Test Cost**: 0.1256
- **Total Test Flip Failure**: 0.1795
- **Total Test Invalidity**: 0.3051 (Cost + Flip Failure)

**Tree Visualization:**

```
🔀 Feature 43: LoanAmount_LTE_7179.4
├── 🔀 Feature 1: Age_LTE_30
│   ├── 🔀 Feature 68: YearsAtCurrentJob:>=4
│   │   ├── 🎯 Action 58741: LoanAmount -2500 AND SavingsAccountBalance:>=500 → 1 AND HasGuarantor → 1
│   │   │       train c=0.1036, f=0.0909, n=11
│   │   │       test  c=0.1089, f=0.7500, n=4
│   │   └── 🎯 Action 88946: PurposeOfLoan:Electronics → 1 AND CriticalAccountOrLoansElsewhere → 1 AND OtherLoansAtBank → 0
│   │           train c=0.2889, f=0.0000, n=15
│   │           test  c=0.2900, f=0.5000, n=2
│   └── 🔀 Feature 53: NumberOfOtherLoansAtBank_LTE_1
│       ├── 🎯 Action 19721: LoanDuration -2 AND LoanAmount -5000 AND PurposeOfLoan:UsedCar → 1
│       │       train c=0.1808, f=0.0833, n=12
│       │       test  c=0.3398, f=0.0000, n=2
│       └── 🎯 Action 61921: LoanAmount -3500 AND PurposeOfLoan:UsedCar → 1 AND SavingsAccountBalance:>=500 → 1
│               train c=0.1196, f=0.0833, n=12
│               test  c=0.1256, f=0.0000, n=2
└── 🔀 Feature 24: LoanDuration_LTE_28
    ├── 🔀 Feature 76: MultipleLiableIndividuals
    │   ├── 🎯 Action 25050: LoanDuration -6 AND LoanAmount -500 AND PurposeOfLoan:UsedCar → 1
    │   │       train c=0.1083, f=0.0385, n=52
    │   │       test  c=0.1027, f=0.1538, n=13
    │   └── 🎯 Action 25129: LoanDuration -6 AND LoanAmount -1000 AND CriticalAccountOrLoansElsewhere → 1
    │           train c=0.2900, f=0.1000, n=10
    └── 🔀 Feature 80: CriticalAccountOrLoansElsewhere
        ├── 🎯 Action 92484: PurposeOfLoan:UsedCar → 1 AND NoCurrentLoan → 0 AND HasGuarantor → 1
        │       train c=0.1006, f=0.0166, n=181
        │       test  c=0.1011, f=0.0000, n=15
        └── 🎯 Action 34429: LoanAmount +500 AND PurposeOfLoan:UsedCar → 1 AND OtherLoansAtBank → 0
                train c=0.1240, f=0.0357, n=28
                test  c=0.1011, f=1.0000, n=1
```

**Graphical Tree:**

![Tree Diagram](plots/tree_solution_1.png)

---

<a id="solution-2" name="solution-2"></a>
**Solution 2**

[↑](#rankings)

**Metrics:**

- **Depth**: 3
- **Nodes**: 7
- **Total Train Cost**: 0.1198
- **Total Train Flip Failure**: 0.0343
- **Total Train Invalidity**: 0.1541 (Cost + Flip Failure)
- **Total Test Cost**: 0.1311
- **Total Test Flip Failure**: 0.1795
- **Total Test Invalidity**: 0.3106 (Cost + Flip Failure)

**Tree Visualization:**

```
🔀 Feature 43: LoanAmount_LTE_7179.4
├── 🔀 Feature 1: Age_LTE_30
│   ├── 🔀 Feature 68: YearsAtCurrentJob:>=4
│   │   ├── 🎯 Action 58741: LoanAmount -2500 AND SavingsAccountBalance:>=500 → 1 AND HasGuarantor → 1
│   │   │       train c=0.1036, f=0.0909, n=11
│   │   │       test  c=0.1089, f=0.7500, n=4
│   │   └── 🎯 Action 88946: PurposeOfLoan:Electronics → 1 AND CriticalAccountOrLoansElsewhere → 1 AND OtherLoansAtBank → 0
│   │           train c=0.2889, f=0.0000, n=15
│   │           test  c=0.2900, f=0.5000, n=2
│   └── 🔀 Feature 53: NumberOfOtherLoansAtBank_LTE_1
│       ├── 🎯 Action 19721: LoanDuration -2 AND LoanAmount -5000 AND PurposeOfLoan:UsedCar → 1
│       │       train c=0.1808, f=0.0833, n=12
│       │       test  c=0.3398, f=0.0000, n=2
│       └── 🎯 Action 67093: LoanAmount -5000 AND PurposeOfLoan:UsedCar → 1 AND HasGuarantor → 1
│               train c=0.1912, f=0.0000, n=12
│               test  c=0.2082, f=0.0000, n=2
└── 🔀 Feature 21: LoanDuration_LTE_24
    ├── 🔀 Feature 62: PurposeOfLoan:NewCar
    │   ├── 🎯 Action 25050: LoanDuration -6 AND LoanAmount -500 AND PurposeOfLoan:UsedCar → 1
    │   │       train c=0.1099, f=0.0702, n=57
    │   │       test  c=0.1057, f=0.1667, n=12
    │   └── 🎯 Action 92245: PurposeOfLoan:UsedCar → 1 AND CheckingAccountBalance:>=200 → 1 AND SavingsAccountBalance:>=500 → 1
    │           train c=0.1089, f=0.1000, n=10
    │           test  c=0.1089, f=0.0000, n=2
    └── 🔀 Feature 80: CriticalAccountOrLoansElsewhere
        ├── 🎯 Action 92484: PurposeOfLoan:UsedCar → 1 AND NoCurrentLoan → 0 AND HasGuarantor → 1
        │       train c=0.1005, f=0.0169, n=177
        │       test  c=0.1011, f=0.0000, n=14
        └── 🎯 Action 34429: LoanAmount +500 AND PurposeOfLoan:UsedCar → 1 AND OtherLoansAtBank → 0
                train c=0.1248, f=0.0370, n=27
                test  c=0.1011, f=1.0000, n=1
```

**Graphical Tree:**

![Tree Diagram](plots/tree_solution_2.png)

---

<a id="solution-3" name="solution-3"></a>
**Solution 3**

[↑](#rankings)

**Metrics:**

- **Depth**: 3
- **Nodes**: 7
- **Total Train Cost**: 0.1171
- **Total Train Flip Failure**: 0.0374
- **Total Train Invalidity**: 0.1545 (Cost + Flip Failure)
- **Total Test Cost**: 0.1269
- **Total Test Flip Failure**: 0.1795
- **Total Test Invalidity**: 0.3064 (Cost + Flip Failure)

**Tree Visualization:**

```
🔀 Feature 43: LoanAmount_LTE_7179.4
├── 🔀 Feature 1: Age_LTE_30
│   ├── 🔀 Feature 68: YearsAtCurrentJob:>=4
│   │   ├── 🎯 Action 58741: LoanAmount -2500 AND SavingsAccountBalance:>=500 → 1 AND HasGuarantor → 1
│   │   │       train c=0.1036, f=0.0909, n=11
│   │   │       test  c=0.1089, f=0.7500, n=4
│   │   └── 🎯 Action 88946: PurposeOfLoan:Electronics → 1 AND CriticalAccountOrLoansElsewhere → 1 AND OtherLoansAtBank → 0
│   │           train c=0.2889, f=0.0000, n=15
│   │           test  c=0.2900, f=0.5000, n=2
│   └── 🔀 Feature 53: NumberOfOtherLoansAtBank_LTE_1
│       ├── 🎯 Action 19721: LoanDuration -2 AND LoanAmount -5000 AND PurposeOfLoan:UsedCar → 1
│       │       train c=0.1808, f=0.0833, n=12
│       │       test  c=0.3398, f=0.0000, n=2
│       └── 🎯 Action 61921: LoanAmount -3500 AND PurposeOfLoan:UsedCar → 1 AND SavingsAccountBalance:>=500 → 1
│               train c=0.1196, f=0.0833, n=12
│               test  c=0.1256, f=0.0000, n=2
└── 🔀 Feature 21: LoanDuration_LTE_24
    ├── 🔀 Feature 62: PurposeOfLoan:NewCar
    │   ├── 🎯 Action 25050: LoanDuration -6 AND LoanAmount -500 AND PurposeOfLoan:UsedCar → 1
    │   │       train c=0.1099, f=0.0702, n=57
    │   │       test  c=0.1057, f=0.1667, n=12
    │   └── 🎯 Action 92245: PurposeOfLoan:UsedCar → 1 AND CheckingAccountBalance:>=200 → 1 AND SavingsAccountBalance:>=500 → 1
    │           train c=0.1089, f=0.1000, n=10
    │           test  c=0.1089, f=0.0000, n=2
    └── 🔀 Feature 80: CriticalAccountOrLoansElsewhere
        ├── 🎯 Action 92484: PurposeOfLoan:UsedCar → 1 AND NoCurrentLoan → 0 AND HasGuarantor → 1
        │       train c=0.1005, f=0.0169, n=177
        │       test  c=0.1011, f=0.0000, n=14
        └── 🎯 Action 34429: LoanAmount +500 AND PurposeOfLoan:UsedCar → 1 AND OtherLoansAtBank → 0
                train c=0.1248, f=0.0370, n=27
                test  c=0.1011, f=1.0000, n=1
```

**Graphical Tree:**

![Tree Diagram](plots/tree_solution_3.png)

---

<a id="solution-4" name="solution-4"></a>
**Solution 4**

[↑](#rankings)

**Metrics:**

- **Depth**: 3
- **Nodes**: 7
- **Total Train Cost**: 0.1147
- **Total Train Flip Failure**: 0.0405
- **Total Train Invalidity**: 0.1552 (Cost + Flip Failure)
- **Total Test Cost**: 0.1250
- **Total Test Flip Failure**: 0.1795
- **Total Test Invalidity**: 0.3045 (Cost + Flip Failure)

**Tree Visualization:**

```
🔀 Feature 43: LoanAmount_LTE_7179.4
├── 🔀 Feature 1: Age_LTE_30
│   ├── 🔀 Feature 68: YearsAtCurrentJob:>=4
│   │   ├── 🎯 Action 58741: LoanAmount -2500 AND SavingsAccountBalance:>=500 → 1 AND HasGuarantor → 1
│   │   │       train c=0.1036, f=0.0909, n=11
│   │   │       test  c=0.1089, f=0.7500, n=4
│   │   └── 🎯 Action 88946: PurposeOfLoan:Electronics → 1 AND CriticalAccountOrLoansElsewhere → 1 AND OtherLoansAtBank → 0
│   │           train c=0.2889, f=0.0000, n=15
│   │           test  c=0.2900, f=0.5000, n=2
│   └── 🔀 Feature 53: NumberOfOtherLoansAtBank_LTE_1
│       ├── 🎯 Action 19721: LoanDuration -2 AND LoanAmount -5000 AND PurposeOfLoan:UsedCar → 1
│       │       train c=0.1808, f=0.0833, n=12
│       │       test  c=0.3398, f=0.0000, n=2
│       └── 🎯 Action 61921: LoanAmount -3500 AND PurposeOfLoan:UsedCar → 1 AND SavingsAccountBalance:>=500 → 1
│               train c=0.1196, f=0.0833, n=12
│               test  c=0.1256, f=0.0000, n=2
└── 🔀 Feature 60: PurposeOfLoan:Furniture
    ├── 🔀 Feature 24: LoanDuration_LTE_28
    │   ├── 🎯 Action 25050: LoanDuration -6 AND LoanAmount -500 AND PurposeOfLoan:UsedCar → 1
    │   │       train c=0.1056, f=0.1042, n=48
    │   │       test  c=0.1009, f=0.0909, n=11
    │   └── 🎯 Action 92484: PurposeOfLoan:UsedCar → 1 AND NoCurrentLoan → 0 AND HasGuarantor → 1
    │           train c=0.1005, f=0.0247, n=162
    │           test  c=0.1011, f=0.0000, n=14
    └── 🔀 Feature 84: OwnsHouse
        ├── 🎯 Action 51622: LoanAmount -500 AND PurposeOfLoan:UsedCar → 1 AND HasGuarantor → 1
        │       train c=0.1098, f=0.0417, n=24
        │       test  c=0.1011, f=1.0000, n=2
        └── 🎯 Action 3305: PurposeOfLoan:UsedCar → 1 AND CheckingAccountBalance:>=200 → 1
                train c=0.1011, f=0.0000, n=37
                test  c=0.1011, f=0.0000, n=2
```

**Graphical Tree:**

![Tree Diagram](plots/tree_solution_4.png)

---

<a id="solution-5" name="solution-5"></a>
**Solution 5**

[↑](#rankings)

**Metrics:**

- **Depth**: 3
- **Nodes**: 7
- **Total Train Cost**: 0.1306
- **Total Train Flip Failure**: 0.0249
- **Total Train Invalidity**: 0.1555 (Cost + Flip Failure)
- **Total Test Cost**: 0.1299
- **Total Test Flip Failure**: 0.1795
- **Total Test Invalidity**: 0.3094 (Cost + Flip Failure)

**Tree Visualization:**

```
🔀 Feature 43: LoanAmount_LTE_7179.4
├── 🔀 Feature 1: Age_LTE_30
│   ├── 🔀 Feature 68: YearsAtCurrentJob:>=4
│   │   ├── 🎯 Action 58741: LoanAmount -2500 AND SavingsAccountBalance:>=500 → 1 AND HasGuarantor → 1
│   │   │       train c=0.1036, f=0.0909, n=11
│   │   │       test  c=0.1089, f=0.7500, n=4
│   │   └── 🎯 Action 88946: PurposeOfLoan:Electronics → 1 AND CriticalAccountOrLoansElsewhere → 1 AND OtherLoansAtBank → 0
│   │           train c=0.2889, f=0.0000, n=15
│   │           test  c=0.2900, f=0.5000, n=2
│   └── 🔀 Feature 53: NumberOfOtherLoansAtBank_LTE_1
│       ├── 🎯 Action 19721: LoanDuration -2 AND LoanAmount -5000 AND PurposeOfLoan:UsedCar → 1
│       │       train c=0.1808, f=0.0833, n=12
│       │       test  c=0.3398, f=0.0000, n=2
│       └── 🎯 Action 67093: LoanAmount -5000 AND PurposeOfLoan:UsedCar → 1 AND HasGuarantor → 1
│               train c=0.1912, f=0.0000, n=12
│               test  c=0.2082, f=0.0000, n=2
└── 🔀 Feature 24: LoanDuration_LTE_28
    ├── 🔀 Feature 76: MultipleLiableIndividuals
    │   ├── 🎯 Action 25050: LoanDuration -6 AND LoanAmount -500 AND PurposeOfLoan:UsedCar → 1
    │   │       train c=0.1083, f=0.0385, n=52
    │   │       test  c=0.1027, f=0.1538, n=13
    │   └── 🎯 Action 26837: LoanDuration -6 AND PurposeOfLoan:UsedCar → 1 AND OwnsHouse → 1
    │           train c=0.4671, f=0.0000, n=10
    └── 🔀 Feature 80: CriticalAccountOrLoansElsewhere
        ├── 🎯 Action 92484: PurposeOfLoan:UsedCar → 1 AND NoCurrentLoan → 0 AND HasGuarantor → 1
        │       train c=0.1006, f=0.0166, n=181
        │       test  c=0.1011, f=0.0000, n=15
        └── 🎯 Action 34429: LoanAmount +500 AND PurposeOfLoan:UsedCar → 1 AND OtherLoansAtBank → 0
                train c=0.1240, f=0.0357, n=28
                test  c=0.1011, f=1.0000, n=1
```

**Graphical Tree:**

![Tree Diagram](plots/tree_solution_5.png)

---

<a id="solution-6" name="solution-6"></a>
**Solution 6**

[↑](#rankings)

**Metrics:**

- **Depth**: 3
- **Nodes**: 7
- **Total Train Cost**: 0.1125
- **Total Train Flip Failure**: 0.0436
- **Total Train Invalidity**: 0.1561 (Cost + Flip Failure)
- **Total Test Cost**: 0.1178
- **Total Test Flip Failure**: 0.1795
- **Total Test Invalidity**: 0.2973 (Cost + Flip Failure)

**Tree Visualization:**

```
🔀 Feature 43: LoanAmount_LTE_7179.4
├── 🔀 Feature 1: Age_LTE_30
│   ├── 🔀 Feature 68: YearsAtCurrentJob:>=4
│   │   ├── 🎯 Action 58741: LoanAmount -2500 AND SavingsAccountBalance:>=500 → 1 AND HasGuarantor → 1
│   │   │       train c=0.1036, f=0.0909, n=11
│   │   │       test  c=0.1089, f=0.7500, n=4
│   │   └── 🎯 Action 88946: PurposeOfLoan:Electronics → 1 AND CriticalAccountOrLoansElsewhere → 1 AND OtherLoansAtBank → 0
│   │           train c=0.2889, f=0.0000, n=15
│   │           test  c=0.2900, f=0.5000, n=2
│   └── 🔀 Feature 53: NumberOfOtherLoansAtBank_LTE_1
│       ├── 🎯 Action 63655: LoanAmount -4000 AND PurposeOfLoan:UsedCar → 1 AND HasGuarantor → 1
│       │       train c=0.1222, f=0.1667, n=12
│       │       test  c=0.1978, f=0.0000, n=2
│       └── 🎯 Action 61921: LoanAmount -3500 AND PurposeOfLoan:UsedCar → 1 AND SavingsAccountBalance:>=500 → 1
│               train c=0.1196, f=0.0833, n=12
│               test  c=0.1256, f=0.0000, n=2
└── 🔀 Feature 60: PurposeOfLoan:Furniture
    ├── 🔀 Feature 24: LoanDuration_LTE_28
    │   ├── 🎯 Action 25050: LoanDuration -6 AND LoanAmount -500 AND PurposeOfLoan:UsedCar → 1
    │   │       train c=0.1056, f=0.1042, n=48
    │   │       test  c=0.1009, f=0.0909, n=11
    │   └── 🎯 Action 92484: PurposeOfLoan:UsedCar → 1 AND NoCurrentLoan → 0 AND HasGuarantor → 1
    │           train c=0.1005, f=0.0247, n=162
    │           test  c=0.1011, f=0.0000, n=14
    └── 🔀 Feature 84: OwnsHouse
        ├── 🎯 Action 51622: LoanAmount -500 AND PurposeOfLoan:UsedCar → 1 AND HasGuarantor → 1
        │       train c=0.1098, f=0.0417, n=24
        │       test  c=0.1011, f=1.0000, n=2
        └── 🎯 Action 3305: PurposeOfLoan:UsedCar → 1 AND CheckingAccountBalance:>=200 → 1
                train c=0.1011, f=0.0000, n=37
                test  c=0.1011, f=0.0000, n=2
```

**Graphical Tree:**

![Tree Diagram](plots/tree_solution_6.png)

---

<a id="solution-7" name="solution-7"></a>
**Solution 7**

[↑](#rankings)

**Metrics:**

- **Depth**: 3
- **Nodes**: 7
- **Total Train Cost**: 0.1110
- **Total Train Flip Failure**: 0.0467
- **Total Train Invalidity**: 0.1577 (Cost + Flip Failure)
- **Total Test Cost**: 0.1242
- **Total Test Flip Failure**: 0.1282
- **Total Test Invalidity**: 0.2524 (Cost + Flip Failure)

**Tree Visualization:**

```
🔀 Feature 43: LoanAmount_LTE_7179.4
├── 🔀 Feature 2: Age_LTE_36
│   ├── 🔀 Feature 25: LoanDuration_LTE_33
│   │   ├── 🎯 Action 88946: PurposeOfLoan:Electronics → 1 AND CriticalAccountOrLoansElsewhere → 1 AND OtherLoansAtBank → 0
│   │   │       train c=0.2886, f=0.0000, n=12
│   │   │       test  c=0.2900, f=0.0000, n=3
│   │   └── 🎯 Action 58741: LoanAmount -2500 AND SavingsAccountBalance:>=500 → 1 AND HasGuarantor → 1
│   │           train c=0.1089, f=0.1000, n=10
│   │           test  c=0.1089, f=1.0000, n=2
│   └── 🔀 Feature 30: LoanDuration_LTE_45
│       ├── 🎯 Action 92331: PurposeOfLoan:UsedCar → 1 AND SavingsAccountBalance:>=500 → 1 AND HasCoapplicant → 0
│       │       train c=0.1082, f=0.1818, n=11
│       │       test  c=0.1089, f=0.0000, n=1
│       └── 🎯 Action 63655: LoanAmount -4000 AND PurposeOfLoan:UsedCar → 1 AND HasGuarantor → 1
│               train c=0.1276, f=0.1176, n=17
│               test  c=0.1787, f=0.0000, n=4
└── 🔀 Feature 60: PurposeOfLoan:Furniture
    ├── 🔀 Feature 24: LoanDuration_LTE_28
    │   ├── 🎯 Action 25050: LoanDuration -6 AND LoanAmount -500 AND PurposeOfLoan:UsedCar → 1
    │   │       train c=0.1056, f=0.1042, n=48
    │   │       test  c=0.1009, f=0.0909, n=11
    │   └── 🎯 Action 92484: PurposeOfLoan:UsedCar → 1 AND NoCurrentLoan → 0 AND HasGuarantor → 1
    │           train c=0.1005, f=0.0247, n=162
    │           test  c=0.1011, f=0.0000, n=14
    └── 🔀 Feature 84: OwnsHouse
        ├── 🎯 Action 51622: LoanAmount -500 AND PurposeOfLoan:UsedCar → 1 AND HasGuarantor → 1
        │       train c=0.1098, f=0.0417, n=24
        │       test  c=0.1011, f=1.0000, n=2
        └── 🎯 Action 3305: PurposeOfLoan:UsedCar → 1 AND CheckingAccountBalance:>=200 → 1
                train c=0.1011, f=0.0000, n=37
                test  c=0.1011, f=0.0000, n=2
```

**Graphical Tree:**

![Tree Diagram](plots/tree_solution_7.png)

---

<a id="solution-8" name="solution-8"></a>
**Solution 8**

[↑](#rankings)

**Metrics:**

- **Depth**: 3
- **Nodes**: 7
- **Total Train Cost**: 0.1372
- **Total Train Flip Failure**: 0.0218
- **Total Train Invalidity**: 0.1590 (Cost + Flip Failure)
- **Total Test Cost**: 0.1315
- **Total Test Flip Failure**: 0.1795
- **Total Test Invalidity**: 0.3110 (Cost + Flip Failure)

**Tree Visualization:**

```
🔀 Feature 43: LoanAmount_LTE_7179.4
├── 🔀 Feature 1: Age_LTE_30
│   ├── 🔀 Feature 68: YearsAtCurrentJob:>=4
│   │   ├── 🎯 Action 58741: LoanAmount -2500 AND SavingsAccountBalance:>=500 → 1 AND HasGuarantor → 1
│   │   │       train c=0.1036, f=0.0909, n=11
│   │   │       test  c=0.1089, f=0.7500, n=4
│   │   └── 🎯 Action 88946: PurposeOfLoan:Electronics → 1 AND CriticalAccountOrLoansElsewhere → 1 AND OtherLoansAtBank → 0
│   │           train c=0.2889, f=0.0000, n=15
│   │           test  c=0.2900, f=0.5000, n=2
│   └── 🔀 Feature 53: NumberOfOtherLoansAtBank_LTE_1
│       ├── 🎯 Action 19721: LoanDuration -2 AND LoanAmount -5000 AND PurposeOfLoan:UsedCar → 1
│       │       train c=0.1808, f=0.0833, n=12
│       │       test  c=0.3398, f=0.0000, n=2
│       └── 🎯 Action 67093: LoanAmount -5000 AND PurposeOfLoan:UsedCar → 1 AND HasGuarantor → 1
│               train c=0.1912, f=0.0000, n=12
│               test  c=0.2082, f=0.0000, n=2
└── 🔀 Feature 24: LoanDuration_LTE_28
    ├── 🔀 Feature 76: MultipleLiableIndividuals
    │   ├── 🎯 Action 25050: LoanDuration -6 AND LoanAmount -500 AND PurposeOfLoan:UsedCar → 1
    │   │       train c=0.1083, f=0.0385, n=52
    │   │       test  c=0.1027, f=0.1538, n=13
    │   └── 🎯 Action 26837: LoanDuration -6 AND PurposeOfLoan:UsedCar → 1 AND OwnsHouse → 1
    │           train c=0.4671, f=0.0000, n=10
    └── 🔀 Feature 80: CriticalAccountOrLoansElsewhere
        ├── 🎯 Action 92484: PurposeOfLoan:UsedCar → 1 AND NoCurrentLoan → 0 AND HasGuarantor → 1
        │       train c=0.1006, f=0.0166, n=181
        │       test  c=0.1011, f=0.0000, n=15
        └── 🎯 Action 7477: LoanDuration +4 AND LoanAmount -1000 AND PurposeOfLoan:UsedCar → 1
                train c=0.1998, f=0.0000, n=28
                test  c=0.1657, f=1.0000, n=1
```

**Graphical Tree:**

![Tree Diagram](plots/tree_solution_8.png)

---

<a id="solution-9" name="solution-9"></a>
**Solution 9**

[↑](#rankings)

**Metrics:**

- **Depth**: 3
- **Nodes**: 7
- **Total Train Cost**: 0.1094
- **Total Train Flip Failure**: 0.0498
- **Total Train Invalidity**: 0.1592 (Cost + Flip Failure)
- **Total Test Cost**: 0.1178
- **Total Test Flip Failure**: 0.1538
- **Total Test Invalidity**: 0.2716 (Cost + Flip Failure)

**Tree Visualization:**

```
🔀 Feature 43: LoanAmount_LTE_7179.4
├── 🔀 Feature 1: Age_LTE_30
│   ├── 🔀 Feature 26: LoanDuration_LTE_36
│   │   ├── 🎯 Action 94754: CheckingAccountBalance:>=200 → 1 AND CriticalAccountOrLoansElsewhere → 1 AND OtherLoansAtBank → 0
│   │   │       train c=0.2748, f=0.1000, n=10
│   │   │       test  c=0.2900, f=0.0000, n=2
│   │   └── 🎯 Action 58741: LoanAmount -2500 AND SavingsAccountBalance:>=500 → 1 AND HasGuarantor → 1
│   │           train c=0.1089, f=0.1250, n=16
│   │           test  c=0.1089, f=0.7500, n=4
│   └── 🔀 Feature 53: NumberOfOtherLoansAtBank_LTE_1
│       ├── 🎯 Action 63655: LoanAmount -4000 AND PurposeOfLoan:UsedCar → 1 AND HasGuarantor → 1
│       │       train c=0.1222, f=0.1667, n=12
│       │       test  c=0.1978, f=0.0000, n=2
│       └── 🎯 Action 61921: LoanAmount -3500 AND PurposeOfLoan:UsedCar → 1 AND SavingsAccountBalance:>=500 → 1
│               train c=0.1196, f=0.0833, n=12
│               test  c=0.1256, f=0.0000, n=2
└── 🔀 Feature 60: PurposeOfLoan:Furniture
    ├── 🔀 Feature 24: LoanDuration_LTE_28
    │   ├── 🎯 Action 25050: LoanDuration -6 AND LoanAmount -500 AND PurposeOfLoan:UsedCar → 1
    │   │       train c=0.1056, f=0.1042, n=48
    │   │       test  c=0.1009, f=0.0909, n=11
    │   └── 🎯 Action 92484: PurposeOfLoan:UsedCar → 1 AND NoCurrentLoan → 0 AND HasGuarantor → 1
    │           train c=0.1005, f=0.0247, n=162
    │           test  c=0.1011, f=0.0000, n=14
    └── 🔀 Feature 84: OwnsHouse
        ├── 🎯 Action 51622: LoanAmount -500 AND PurposeOfLoan:UsedCar → 1 AND HasGuarantor → 1
        │       train c=0.1098, f=0.0417, n=24
        │       test  c=0.1011, f=1.0000, n=2
        └── 🎯 Action 3305: PurposeOfLoan:UsedCar → 1 AND CheckingAccountBalance:>=200 → 1
                train c=0.1011, f=0.0000, n=37
                test  c=0.1011, f=0.0000, n=2
```

**Graphical Tree:**

![Tree Diagram](plots/tree_solution_9.png)

---


---

*Top 10 solutions extracted from 320 total solutions*

