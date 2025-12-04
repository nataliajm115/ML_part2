# TREE BASED METHODS
## Libraries used:
```python

```

## Reading data
For this report I will analyse the OJ dataset. The OJ dataset contains data on orange juice purchases, 
including customer demographics, product attributes, loyalty measures, and price differences between two brands 
(CH and MM). Our goal is to predict which brand the customer purchased (Purchase = CH or MM) based on the other 
variables.

As the exercise advised, the training set is composed of 800 randomly chosen observations.

## Creating the first tree:
*Figure 1: classification tree*
![tree](IMAGES/tree.png)
This is the first unpruned tree I created using the *DecisionTreeClassifier* on the train test and then making 
predictions. It has an accuracy of about 74.8%, however we can clearly see in the picture that the tree is overfitting. 
to the training data as it grows deep (161 leaves) and is hard to interpret. The node colors show that most leaves are 
nearly pure, meaning the tree is memorizing training patters rather than learning general rules. 
This motivates pruning to obtain a smaller, more interpretable tree.

## Text summary
```text
|--- LoyalCH <= 0.48
|   |--- LoyalCH <= 0.05
|   |   |--- class: MM
|   |--- LoyalCH >  0.05
|   |   |--- SalePriceMM <= 2.04
|   |   |   |--- ListPriceDiff <= 0.13
|   |   |   |   |--- StoreID <= 3.50
|   |   |   |   |   |--- LoyalCH <= 0.09
|   |   |   |   |   |   |--- WeekofPurchase <= 249.50
|   |   |   |   |   |   |   |--- class: MM
|   |   |   |   |   |   |--- WeekofPurchase >  249.50
|   |   |   |   |   |   |   |--- class: CH
|   |   |   |   |   |--- LoyalCH >  0.09
|   |   |   |   |   |   |--- LoyalCH <= 0.41
|   |   |   |   |   |   |   |--- SpecialCH <= 0.50
|   |   |   |   |   |   |   |   |--- PriceCH <= 1.74
|   |   |   |   |   |   |   |   |   |--- class: MM
|   |   |   |   |   |   |   |   |--- PriceCH >  1.74
|   |   |   |   |   |   |   |   |   |--- LoyalCH <= 0.15
|   |   |   |   |   |   |   |   |   |   |--- class: CH
|   |   |   |   |   |   |   |   |   |--- LoyalCH >  0.15
|   |   |   |   |   |   |   |   |   |   |--- WeekofPurchase <= 230.00
|   |   |   |   |   |   |   |   |   |   |   |--- truncated branch of depth 2
|   |   |   |   |   |   |   |   |   |   |--- WeekofPurchase >  230.00
|   |   |   |   |   |   |   |   |   |   |   |--- truncated branch of depth 3
|   |   |   |   |   |   |   |--- SpecialCH >  0.50
|   |   |   |   |   |   |   |   |--- PctDiscMM <= 0.06
|   |   |   |   |   |   |   |   |   |--- class: MM
|   |   |   |   |   |   |   |   |--- PctDiscMM >  0.06
|   |   |   |   |   |   |   |   |   |--- class: CH
|   |   |   |   |   |   |--- LoyalCH >  0.41
|   |   |   |   |   |   |   |--- PctDiscCH <= 0.05
|   |   |   |   |   |   |   |   |--- STORE <= 2.50
|   |   |   |   |   |   |   |   |   |--- class: CH
|   |   |   |   |   |   |   |   |--- STORE >  2.50
|   |   |   |   |   |   |   |   |   |--- class: MM
|   |   |   |   |   |   |   |--- PctDiscCH >  0.05
|   |   |   |   |   |   |   |   |--- class: MM
|   |   |   |   |--- StoreID >  3.50
|   |   |   |   |   |--- WeekofPurchase <= 229.50
|   |   |   |   |   |   |--- class: CH
|   |   |   |   |   |--- WeekofPurchase >  229.50
|   |   |   |   |   |   |--- LoyalCH <= 0.35
|   |   |   |   |   |   |   |--- class: MM
|   |   |   |   |   |   |--- LoyalCH >  0.35
|   |   |   |   |   |   |   |--- class: CH
|   |   |   |--- ListPriceDiff >  0.13
|   |   |   |   |--- StoreID <= 1.50
|   |   |   |   |   |--- PctDiscMM <= 0.08
|   |   |   |   |   |   |--- WeekofPurchase <= 234.50
|   |   |   |   |   |   |   |--- LoyalCH <= 0.46
|   |   |   |   |   |   |   |   |--- class: CH
|   |   |   |   |   |   |   |--- LoyalCH >  0.46
|   |   |   |   |   |   |   |   |--- class: MM
|   |   |   |   |   |   |--- WeekofPurchase >  234.50
|   |   |   |   |   |   |   |--- WeekofPurchase <= 237.50
|   |   |   |   |   |   |   |   |--- class: MM
|   |   |   |   |   |   |   |--- WeekofPurchase >  237.50
|   |   |   |   |   |   |   |   |--- LoyalCH <= 0.33
|   |   |   |   |   |   |   |   |   |--- class: CH
|   |   |   |   |   |   |   |   |--- LoyalCH >  0.33
|   |   |   |   |   |   |   |   |   |--- LoyalCH <= 0.42
|   |   |   |   |   |   |   |   |   |   |--- class: MM
|   |   |   |   |   |   |   |   |   |--- LoyalCH >  0.42
|   |   |   |   |   |   |   |   |   |   |--- class: CH
|   |   |   |   |   |--- PctDiscMM >  0.08
|   |   |   |   |   |   |--- class: MM
|   |   |   |   |--- StoreID >  1.50
|   |   |   |   |   |--- SalePriceCH <= 1.49
|   |   |   |   |   |   |--- LoyalCH <= 0.27
|   |   |   |   |   |   |   |--- class: MM
|   |   |   |   |   |   |--- LoyalCH >  0.27
|   |   |   |   |   |   |   |--- LoyalCH <= 0.41
|   |   |   |   |   |   |   |   |--- class: CH
|   |   |   |   |   |   |   |--- LoyalCH >  0.41
|   |   |   |   |   |   |   |   |--- class: MM
|   |   |   |   |   |--- SalePriceCH >  1.49
|   |   |   |   |   |   |--- LoyalCH <= 0.09
|   |   |   |   |   |   |   |--- LoyalCH <= 0.08
|   |   |   |   |   |   |   |   |--- class: MM
|   |   |   |   |   |   |   |--- LoyalCH >  0.08
|   |   |   |   |   |   |   |   |--- class: CH
|   |   |   |   |   |   |--- LoyalCH >  0.09
|   |   |   |   |   |   |   |--- WeekofPurchase <= 237.50
|   |   |   |   |   |   |   |   |--- WeekofPurchase <= 236.50
|   |   |   |   |   |   |   |   |   |--- class: MM
|   |   |   |   |   |   |   |   |--- WeekofPurchase >  236.50
|   |   |   |   |   |   |   |   |   |--- PriceDiff <= 0.04
|   |   |   |   |   |   |   |   |   |   |--- LoyalCH <= 0.21
|   |   |   |   |   |   |   |   |   |   |   |--- class: MM
|   |   |   |   |   |   |   |   |   |   |--- LoyalCH >  0.21
|   |   |   |   |   |   |   |   |   |   |   |--- class: CH
|   |   |   |   |   |   |   |   |   |--- PriceDiff >  0.04
|   |   |   |   |   |   |   |   |   |   |--- class: MM
|   |   |   |   |   |   |   |--- WeekofPurchase >  237.50
|   |   |   |   |   |   |   |   |--- class: MM
|   |   |--- SalePriceMM >  2.04
|   |   |   |--- LoyalCH <= 0.28
|   |   |   |   |--- WeekofPurchase <= 250.00
|   |   |   |   |   |--- LoyalCH <= 0.14
|   |   |   |   |   |   |--- LoyalCH <= 0.12
|   |   |   |   |   |   |   |--- LoyalCH <= 0.06
|   |   |   |   |   |   |   |   |--- STORE <= 1.50
|   |   |   |   |   |   |   |   |   |--- class: MM
|   |   |   |   |   |   |   |   |--- STORE >  1.50
|   |   |   |   |   |   |   |   |   |--- class: CH
|   |   |   |   |   |   |   |--- LoyalCH >  0.06
|   |   |   |   |   |   |   |   |--- class: MM
|   |   |   |   |   |   |--- LoyalCH >  0.12
|   |   |   |   |   |   |   |--- class: CH
|   |   |   |   |   |--- LoyalCH >  0.14
|   |   |   |   |   |   |--- class: MM
|   |   |   |   |--- WeekofPurchase >  250.00
|   |   |   |   |   |--- WeekofPurchase <= 274.50
|   |   |   |   |   |   |--- LoyalCH <= 0.09
|   |   |   |   |   |   |   |--- class: MM
|   |   |   |   |   |   |--- LoyalCH >  0.09
|   |   |   |   |   |   |   |--- LoyalCH <= 0.27
|   |   |   |   |   |   |   |   |--- STORE <= 1.00
|   |   |   |   |   |   |   |   |   |--- LoyalCH <= 0.18
|   |   |   |   |   |   |   |   |   |   |--- class: MM
|   |   |   |   |   |   |   |   |   |--- LoyalCH >  0.18
|   |   |   |   |   |   |   |   |   |   |--- WeekofPurchase <= 268.00
|   |   |   |   |   |   |   |   |   |   |   |--- class: CH
|   |   |   |   |   |   |   |   |   |   |--- WeekofPurchase >  268.00
|   |   |   |   |   |   |   |   |   |   |   |--- class: MM
|   |   |   |   |   |   |   |   |--- STORE >  1.00
|   |   |   |   |   |   |   |   |   |--- WeekofPurchase <= 252.50
|   |   |   |   |   |   |   |   |   |   |--- LoyalCH <= 0.17
|   |   |   |   |   |   |   |   |   |   |   |--- class: MM
|   |   |   |   |   |   |   |   |   |   |--- LoyalCH >  0.17
|   |   |   |   |   |   |   |   |   |   |   |--- class: CH
|   |   |   |   |   |   |   |   |   |--- WeekofPurchase >  252.50
|   |   |   |   |   |   |   |   |   |   |--- class: CH
|   |   |   |   |   |   |   |--- LoyalCH >  0.27
|   |   |   |   |   |   |   |   |--- class: MM
|   |   |   |   |   |--- WeekofPurchase >  274.50
|   |   |   |   |   |   |--- class: MM
|   |   |   |--- LoyalCH >  0.28
|   |   |   |   |--- LoyalCH <= 0.30
|   |   |   |   |   |--- class: CH
|   |   |   |   |--- LoyalCH >  0.30
|   |   |   |   |   |--- LoyalCH <= 0.31
|   |   |   |   |   |   |--- class: MM
|   |   |   |   |   |--- LoyalCH >  0.31
|   |   |   |   |   |   |--- SpecialMM <= 0.50
|   |   |   |   |   |   |   |--- WeekofPurchase <= 257.00
|   |   |   |   |   |   |   |   |--- LoyalCH <= 0.33
|   |   |   |   |   |   |   |   |   |--- PctDiscCH <= 0.03
|   |   |   |   |   |   |   |   |   |   |--- class: MM
|   |   |   |   |   |   |   |   |   |--- PctDiscCH >  0.03
|   |   |   |   |   |   |   |   |   |   |--- class: CH
|   |   |   |   |   |   |   |   |--- LoyalCH >  0.33
|   |   |   |   |   |   |   |   |   |--- PriceDiff <= 0.38
|   |   |   |   |   |   |   |   |   |   |--- LoyalCH <= 0.42
|   |   |   |   |   |   |   |   |   |   |   |--- truncated branch of depth 3
|   |   |   |   |   |   |   |   |   |   |--- LoyalCH >  0.42
|   |   |   |   |   |   |   |   |   |   |   |--- truncated branch of depth 3
|   |   |   |   |   |   |   |   |   |--- PriceDiff >  0.38
|   |   |   |   |   |   |   |   |   |   |--- class: MM
|   |   |   |   |   |   |   |--- WeekofPurchase >  257.00
|   |   |   |   |   |   |   |   |--- LoyalCH <= 0.41
|   |   |   |   |   |   |   |   |   |--- SalePriceCH <= 1.81
|   |   |   |   |   |   |   |   |   |   |--- class: CH
|   |   |   |   |   |   |   |   |   |--- SalePriceCH >  1.81
|   |   |   |   |   |   |   |   |   |   |--- LoyalCH <= 0.36
|   |   |   |   |   |   |   |   |   |   |   |--- truncated branch of depth 5
|   |   |   |   |   |   |   |   |   |   |--- LoyalCH >  0.36
|   |   |   |   |   |   |   |   |   |   |   |--- truncated branch of depth 2
|   |   |   |   |   |   |   |   |--- LoyalCH >  0.41
|   |   |   |   |   |   |   |   |   |--- LoyalCH <= 0.43
|   |   |   |   |   |   |   |   |   |   |--- class: MM
|   |   |   |   |   |   |   |   |   |--- LoyalCH >  0.43
|   |   |   |   |   |   |   |   |   |   |--- LoyalCH <= 0.48
|   |   |   |   |   |   |   |   |   |   |   |--- class: CH
|   |   |   |   |   |   |   |   |   |   |--- LoyalCH >  0.48
|   |   |   |   |   |   |   |   |   |   |   |--- class: MM
|   |   |   |   |   |   |--- SpecialMM >  0.50
|   |   |   |   |   |   |   |--- STORE <= 0.50
|   |   |   |   |   |   |   |   |--- LoyalCH <= 0.33
|   |   |   |   |   |   |   |   |   |--- class: CH
|   |   |   |   |   |   |   |   |--- LoyalCH >  0.33
|   |   |   |   |   |   |   |   |   |--- LoyalCH <= 0.36
|   |   |   |   |   |   |   |   |   |   |--- class: MM
|   |   |   |   |   |   |   |   |   |--- LoyalCH >  0.36
|   |   |   |   |   |   |   |   |   |   |--- LoyalCH <= 0.39
|   |   |   |   |   |   |   |   |   |   |   |--- class: CH
|   |   |   |   |   |   |   |   |   |   |--- LoyalCH >  0.39
|   |   |   |   |   |   |   |   |   |   |   |--- class: CH
|   |   |   |   |   |   |   |--- STORE >  0.50
|   |   |   |   |   |   |   |   |--- class: MM
|--- LoyalCH >  0.48
|   |--- PriceDiff <= 0.01
|   |   |--- LoyalCH <= 0.76
|   |   |   |--- ListPriceDiff <= 0.23
|   |   |   |   |--- WeekofPurchase <= 230.50
|   |   |   |   |   |--- LoyalCH <= 0.51
|   |   |   |   |   |   |--- class: MM
|   |   |   |   |   |--- LoyalCH >  0.51
|   |   |   |   |   |   |--- WeekofPurchase <= 228.50
|   |   |   |   |   |   |   |--- LoyalCH <= 0.74
|   |   |   |   |   |   |   |   |--- class: CH
|   |   |   |   |   |   |   |--- LoyalCH >  0.74
|   |   |   |   |   |   |   |   |--- WeekofPurchase <= 227.50
|   |   |   |   |   |   |   |   |   |--- class: CH
|   |   |   |   |   |   |   |   |--- WeekofPurchase >  227.50
|   |   |   |   |   |   |   |   |   |--- class: MM
|   |   |   |   |   |   |--- WeekofPurchase >  228.50
|   |   |   |   |   |   |   |--- StoreID <= 3.50
|   |   |   |   |   |   |   |   |--- class: MM
|   |   |   |   |   |   |   |--- StoreID >  3.50
|   |   |   |   |   |   |   |   |--- class: CH
|   |   |   |   |--- WeekofPurchase >  230.50
|   |   |   |   |   |--- DiscCH <= 0.15
|   |   |   |   |   |   |--- LoyalCH <= 0.64
|   |   |   |   |   |   |   |--- class: MM
|   |   |   |   |   |   |--- LoyalCH >  0.64
|   |   |   |   |   |   |   |--- LoyalCH <= 0.67
|   |   |   |   |   |   |   |   |--- class: CH
|   |   |   |   |   |   |   |--- LoyalCH >  0.67
|   |   |   |   |   |   |   |   |--- PctDiscMM <= 0.30
|   |   |   |   |   |   |   |   |   |--- class: MM
|   |   |   |   |   |   |   |   |--- PctDiscMM >  0.30
|   |   |   |   |   |   |   |   |   |--- LoyalCH <= 0.71
|   |   |   |   |   |   |   |   |   |   |--- SalePriceMM <= 1.38
|   |   |   |   |   |   |   |   |   |   |   |--- class: MM
|   |   |   |   |   |   |   |   |   |   |--- SalePriceMM >  1.38
|   |   |   |   |   |   |   |   |   |   |   |--- class: CH
|   |   |   |   |   |   |   |   |   |--- LoyalCH >  0.71
|   |   |   |   |   |   |   |   |   |   |--- class: MM
|   |   |   |   |   |--- DiscCH >  0.15
|   |   |   |   |   |   |--- class: CH
|   |   |   |--- ListPriceDiff >  0.23
|   |   |   |   |--- WeekofPurchase <= 233.50
|   |   |   |   |   |--- class: CH
|   |   |   |   |--- WeekofPurchase >  233.50
|   |   |   |   |   |--- WeekofPurchase <= 234.50
|   |   |   |   |   |   |--- LoyalCH <= 0.55
|   |   |   |   |   |   |   |--- class: MM
|   |   |   |   |   |   |--- LoyalCH >  0.55
|   |   |   |   |   |   |   |--- class: MM
|   |   |   |   |   |--- WeekofPurchase >  234.50
|   |   |   |   |   |   |--- WeekofPurchase <= 258.00
|   |   |   |   |   |   |   |--- class: CH
|   |   |   |   |   |   |--- WeekofPurchase >  258.00
|   |   |   |   |   |   |   |--- LoyalCH <= 0.58
|   |   |   |   |   |   |   |   |--- class: CH
|   |   |   |   |   |   |   |--- LoyalCH >  0.58
|   |   |   |   |   |   |   |   |--- LoyalCH <= 0.67
|   |   |   |   |   |   |   |   |   |--- class: MM
|   |   |   |   |   |   |   |   |--- LoyalCH >  0.67
|   |   |   |   |   |   |   |   |   |--- WeekofPurchase <= 263.00
|   |   |   |   |   |   |   |   |   |   |--- class: CH
|   |   |   |   |   |   |   |   |   |--- WeekofPurchase >  263.00
|   |   |   |   |   |   |   |   |   |   |--- class: MM
|   |   |--- LoyalCH >  0.76
|   |   |   |--- PriceDiff <= -0.39
|   |   |   |   |--- STORE <= 1.50
|   |   |   |   |   |--- LoyalCH <= 0.98
|   |   |   |   |   |   |--- class: MM
|   |   |   |   |   |--- LoyalCH >  0.98
|   |   |   |   |   |   |--- SpecialMM <= 0.50
|   |   |   |   |   |   |   |--- LoyalCH <= 1.00
|   |   |   |   |   |   |   |   |--- class: MM
|   |   |   |   |   |   |   |--- LoyalCH >  1.00
|   |   |   |   |   |   |   |   |--- class: CH
|   |   |   |   |   |   |--- SpecialMM >  0.50
|   |   |   |   |   |   |   |--- class: CH
|   |   |   |   |--- STORE >  1.50
|   |   |   |   |   |--- class: CH
|   |   |   |--- PriceDiff >  -0.39
|   |   |   |   |--- StoreID <= 2.50
|   |   |   |   |   |--- PriceCH <= 1.75
|   |   |   |   |   |   |--- WeekofPurchase <= 240.50
|   |   |   |   |   |   |   |--- class: CH
|   |   |   |   |   |   |--- WeekofPurchase >  240.50
|   |   |   |   |   |   |   |--- class: MM
|   |   |   |   |   |--- PriceCH >  1.75
|   |   |   |   |   |   |--- class: CH
|   |   |   |   |--- StoreID >  2.50
|   |   |   |   |   |--- class: CH
|   |--- PriceDiff >  0.01
|   |   |--- LoyalCH <= 0.54
|   |   |   |--- ListPriceDiff <= 0.39
|   |   |   |   |--- PriceDiff <= 0.23
|   |   |   |   |   |--- LoyalCH <= 0.51
|   |   |   |   |   |   |--- WeekofPurchase <= 248.50
|   |   |   |   |   |   |   |--- SalePriceCH <= 1.62
|   |   |   |   |   |   |   |   |--- class: CH
|   |   |   |   |   |   |   |--- SalePriceCH >  1.62
|   |   |   |   |   |   |   |   |--- WeekofPurchase <= 245.50
|   |   |   |   |   |   |   |   |   |--- class: MM
|   |   |   |   |   |   |   |   |--- WeekofPurchase >  245.50
|   |   |   |   |   |   |   |   |   |--- PriceDiff <= 0.22
|   |   |   |   |   |   |   |   |   |   |--- class: CH
|   |   |   |   |   |   |   |   |   |--- PriceDiff >  0.22
|   |   |   |   |   |   |   |   |   |   |--- class: MM
|   |   |   |   |   |   |--- WeekofPurchase >  248.50
|   |   |   |   |   |   |   |--- SalePriceCH <= 1.62
|   |   |   |   |   |   |   |   |--- class: CH
|   |   |   |   |   |   |   |--- SalePriceCH >  1.62
|   |   |   |   |   |   |   |   |--- class: CH
|   |   |   |   |   |--- LoyalCH >  0.51
|   |   |   |   |   |   |--- class: MM
|   |   |   |   |--- PriceDiff >  0.23
|   |   |   |   |   |--- PriceCH <= 1.72
|   |   |   |   |   |   |--- SalePriceCH <= 1.54
|   |   |   |   |   |   |   |--- class: CH
|   |   |   |   |   |   |--- SalePriceCH >  1.54
|   |   |   |   |   |   |   |--- class: MM
|   |   |   |   |   |--- PriceCH >  1.72
|   |   |   |   |   |   |--- LoyalCH <= 0.53
|   |   |   |   |   |   |   |--- SalePriceCH <= 1.93
|   |   |   |   |   |   |   |   |--- class: CH
|   |   |   |   |   |   |   |--- SalePriceCH >  1.93
|   |   |   |   |   |   |   |   |--- ListPriceDiff <= 0.27
|   |   |   |   |   |   |   |   |   |--- WeekofPurchase <= 251.50
|   |   |   |   |   |   |   |   |   |   |--- STORE <= 3.50
|   |   |   |   |   |   |   |   |   |   |   |--- truncated branch of depth 4
|   |   |   |   |   |   |   |   |   |   |--- STORE >  3.50
|   |   |   |   |   |   |   |   |   |   |   |--- class: CH
|   |   |   |   |   |   |   |   |   |--- WeekofPurchase >  251.50
|   |   |   |   |   |   |   |   |   |   |--- class: MM
|   |   |   |   |   |   |   |   |--- ListPriceDiff >  0.27
|   |   |   |   |   |   |   |   |   |--- class: CH
|   |   |   |   |   |   |--- LoyalCH >  0.53
|   |   |   |   |   |   |   |--- class: MM
|   |   |   |--- ListPriceDiff >  0.39
|   |   |   |   |--- class: MM
|   |   |--- LoyalCH >  0.54
|   |   |   |--- STORE <= 1.50
|   |   |   |   |--- ListPriceDiff <= 0.23
|   |   |   |   |   |--- SalePriceMM <= 1.84
|   |   |   |   |   |   |--- LoyalCH <= 0.71
|   |   |   |   |   |   |   |--- class: CH
|   |   |   |   |   |   |--- LoyalCH >  0.71
|   |   |   |   |   |   |   |--- class: CH
|   |   |   |   |   |--- SalePriceMM >  1.84
|   |   |   |   |   |   |--- WeekofPurchase <= 240.50
|   |   |   |   |   |   |   |--- LoyalCH <= 0.93
|   |   |   |   |   |   |   |   |--- class: CH
|   |   |   |   |   |   |   |--- LoyalCH >  0.93
|   |   |   |   |   |   |   |   |--- LoyalCH <= 0.97
|   |   |   |   |   |   |   |   |   |--- class: MM
|   |   |   |   |   |   |   |   |--- LoyalCH >  0.97
|   |   |   |   |   |   |   |   |   |--- class: CH
|   |   |   |   |   |   |--- WeekofPurchase >  240.50
|   |   |   |   |   |   |   |--- class: CH
|   |   |   |   |--- ListPriceDiff >  0.23
|   |   |   |   |   |--- class: CH
|   |   |   |--- STORE >  1.50
|   |   |   |   |--- PriceDiff <= 0.31
|   |   |   |   |   |--- LoyalCH <= 0.61
|   |   |   |   |   |   |--- LoyalCH <= 0.60
|   |   |   |   |   |   |   |--- SalePriceCH <= 1.94
|   |   |   |   |   |   |   |   |--- LoyalCH <= 0.56
|   |   |   |   |   |   |   |   |   |--- class: CH
|   |   |   |   |   |   |   |   |--- LoyalCH >  0.56
|   |   |   |   |   |   |   |   |   |--- LoyalCH <= 0.57
|   |   |   |   |   |   |   |   |   |   |--- class: MM
|   |   |   |   |   |   |   |   |   |--- LoyalCH >  0.57
|   |   |   |   |   |   |   |   |   |   |--- WeekofPurchase <= 257.00
|   |   |   |   |   |   |   |   |   |   |   |--- class: CH
|   |   |   |   |   |   |   |   |   |   |--- WeekofPurchase >  257.00
|   |   |   |   |   |   |   |   |   |   |   |--- truncated branch of depth 4
|   |   |   |   |   |   |   |--- SalePriceCH >  1.94
|   |   |   |   |   |   |   |   |--- class: CH
|   |   |   |   |   |   |--- LoyalCH >  0.60
|   |   |   |   |   |   |   |--- class: MM
|   |   |   |   |   |--- LoyalCH >  0.61
|   |   |   |   |   |   |--- SpecialCH <= 0.50
|   |   |   |   |   |   |   |--- LoyalCH <= 0.92
|   |   |   |   |   |   |   |   |--- ListPriceDiff <= 0.14
|   |   |   |   |   |   |   |   |   |--- StoreID <= 3.50
|   |   |   |   |   |   |   |   |   |   |--- class: MM
|   |   |   |   |   |   |   |   |   |--- StoreID >  3.50
|   |   |   |   |   |   |   |   |   |   |--- LoyalCH <= 0.87
|   |   |   |   |   |   |   |   |   |   |   |--- class: CH
|   |   |   |   |   |   |   |   |   |   |--- LoyalCH >  0.87
|   |   |   |   |   |   |   |   |   |   |   |--- class: MM
|   |   |   |   |   |   |   |   |--- ListPriceDiff >  0.14
|   |   |   |   |   |   |   |   |   |--- WeekofPurchase <= 240.00
|   |   |   |   |   |   |   |   |   |   |--- LoyalCH <= 0.76
|   |   |   |   |   |   |   |   |   |   |   |--- class: CH
|   |   |   |   |   |   |   |   |   |   |--- LoyalCH >  0.76
|   |   |   |   |   |   |   |   |   |   |   |--- truncated branch of depth 2
|   |   |   |   |   |   |   |   |   |--- WeekofPurchase >  240.00
|   |   |   |   |   |   |   |   |   |   |--- class: CH
|   |   |   |   |   |   |   |--- LoyalCH >  0.92
|   |   |   |   |   |   |   |   |--- LoyalCH <= 0.93
|   |   |   |   |   |   |   |   |   |--- class: MM
|   |   |   |   |   |   |   |   |--- LoyalCH >  0.93
|   |   |   |   |   |   |   |   |   |--- LoyalCH <= 0.99
|   |   |   |   |   |   |   |   |   |   |--- LoyalCH <= 0.98
|   |   |   |   |   |   |   |   |   |   |   |--- truncated branch of depth 4
|   |   |   |   |   |   |   |   |   |   |--- LoyalCH >  0.98
|   |   |   |   |   |   |   |   |   |   |   |--- class: MM
|   |   |   |   |   |   |   |   |   |--- LoyalCH >  0.99
|   |   |   |   |   |   |   |   |   |   |--- class: CH
|   |   |   |   |   |   |--- SpecialCH >  0.50
|   |   |   |   |   |   |   |--- LoyalCH <= 0.76
|   |   |   |   |   |   |   |   |--- class: CH
|   |   |   |   |   |   |   |--- LoyalCH >  0.76
|   |   |   |   |   |   |   |   |--- LoyalCH <= 0.92
|   |   |   |   |   |   |   |   |   |--- class: MM
|   |   |   |   |   |   |   |   |--- LoyalCH >  0.92
|   |   |   |   |   |   |   |   |   |--- class: CH
|   |   |   |   |--- PriceDiff >  0.31
|   |   |   |   |   |--- class: CH
```

