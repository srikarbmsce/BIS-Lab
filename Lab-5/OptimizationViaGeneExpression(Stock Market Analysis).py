# STOCK MARKET ANALYSIS USING
# GENE EXPRESSION PROGRAMMING (GEP)

import random

random.seed(10)

# STEP 1: STOCK MARKET DATA
# Format: Open, High, Low, Close, Volume

stock_data = [
    [100,105,98,103,1000],
    [103,108,101,106,1100],
    [106,110,104,108,1200],
    [108,112,105,107,1150],
    [107,111,104,109,1300],
    [109,114,107,112,1400],
    [112,116,110,115,1500],
    [115,118,112,114,1450],
    [114,119,112,117,1600],
    [117,121,115,120,1700],
    [120,124,118,122,1800],
    [122,126,119,121,1750],
    [121,125,118,123,1900],
    [123,128,120,126,2000],
    [126,130,124,129,2100],
    [129,133,126,131,2200],
    [131,135,128,130,2150],
    [130,134,127,132,2300],
    [132,137,129,135,2400],
    [135,140,132,138,2500],
    [138,142,135,140,2600],
    [140,145,137,143,2700],
    [143,148,140,146,2800],
    [146,150,143,148,2900],
    [148,153,145,151,3000],
    [151,156,148,154,3100],
    [154,159,151,157,3200],
    [157,162,154,160,3300],
    [160,165,157,163,3400],
    [163,168,160,166,3500]
]

# STEP 2: DATA PREPROCESSING

def prepare_data(data):

    X = []
    Y = []

    for i in range(1, len(data)-1):

        previous = data[i-1]
        current = data[i]
        next_day = data[i+1]

        features = [
            current[0] / current[3] - 1,
            current[1] / current[3] - 1,
            current[2] / current[3] - 1,
            current[3] / previous[3] - 1,
            current[4] / previous[4] - 1
        ]

        target = next_day[3] / current[3] - 1

        X.append(features)
        Y.append(target)

    return X, Y


X, Y = prepare_data(stock_data)

split = int(len(X) * 0.75)

X_train = X[:split]
Y_train = Y[:split]

X_test = X[split:]
Y_test = Y[split:]


# STEP 3: GENE EXPRESSION SETTINGS

FUNCTIONS = ['+', '-', '*', '/']

TERMINALS = [
    'X0', 'X1', 'X2', 'X3', 'X4', 'C0', 'C1'
]

HEAD = 5
TAIL = HEAD + 1

GENE_LENGTH = HEAD + TAIL

POPULATION_SIZE = 60
GENERATIONS = 40
MUTATION_RATE = 0.08


# STEP 4: INITIAL GENE POPULATION

def create_gene():

    gene = []

    # Head can contain functions or terminals
    for i in range(HEAD):

        if random.random() < 0.5:
            gene.append(random.choice(FUNCTIONS))
        else:
            gene.append(random.choice(TERMINALS))

    # Tail contains only terminals
    for i in range(TAIL):
        gene.append(random.choice(TERMINALS))

    return gene


def create_population():

    population = []

    for i in range(POPULATION_SIZE):
        population.append(create_gene())

    return population


# STEP 5: GENE EXPRESSION
# Convert chromosome into expression tree

def decode(gene):

    position = [0]

    def build():

        symbol = gene[position[0]]
        position[0] += 1

        if symbol in FUNCTIONS:

            left = build()
            right = build()

            return (symbol, left, right)

        return symbol

    return build()


# STEP 6: EVALUATE EXPRESSION

def calculate(tree, features):

    if isinstance(tree, str):

        if tree.startswith('X'):
            return features[int(tree[1])]

        if tree == 'C0':
            return 0.0

        if tree == 'C1':
            return 1.0

    operator = tree[0]

    a = calculate(tree[1], features)
    b = calculate(tree[2], features)

    if operator == '+':
        return a + b

    elif operator == '-':
        return a - b

    elif operator == '*':
        return a * b

    elif operator == '/':

        if abs(b) < 0.000001:
            return a

        return a / b


# STEP 7: FITNESS FUNCTION

def fitness(gene):

    tree = decode(gene)

    error = 0

    try:

        for i in range(len(X_train)):

            prediction = calculate(tree, X_train[i])

            if abs(prediction) > 10:
                return 1000000

            error += abs(prediction - Y_train[i])

        mae = error / len(X_train)

        # Small complexity penalty
        complexity = sum(
            1 for symbol in gene
            if symbol in FUNCTIONS
        )

        return mae + 0.0001 * complexity

    except (ArithmeticError, OverflowError):
        return 1000000


# STEP 8: SELECTION

def selection(population):

    candidates = random.sample(
        population, 3
    )

    best = min(candidates, key=fitness)

    return best[:]


# STEP 9: CROSSOVER

def crossover(parent1, parent2):

    child1 = parent1[:]
    child2 = parent2[:]

    # Crossover in head
    point = random.randint(1, HEAD-1)

    child1[:point], child2[:point] = (
        child2[:point], child1[:point]
    )

    # Crossover in tail
    point = random.randint(1, TAIL-1)

    child1[HEAD:HEAD+point], child2[HEAD:HEAD+point] = (
        child2[HEAD:HEAD+point],
        child1[HEAD:HEAD+point]
    )

    return child1, child2


# STEP 10: MUTATION

def mutation(gene):

    for i in range(GENE_LENGTH):

        if random.random() < MUTATION_RATE:

            if i < HEAD:

                gene[i] = random.choice(
                    FUNCTIONS + TERMINALS
                )

            else:

                gene[i] = random.choice(TERMINALS)

    return gene


# STEP 11: DISPLAY EXPRESSION

def show_expression(tree):

    if isinstance(tree, str):
        return tree

    return "(" + show_expression(tree[1]) + \
        " " + tree[0] + " " + \
        show_expression(tree[2]) + ")"


# STEP 12: GEP OPTIMIZATION

def optimize():

    population = create_population()

    best_gene = None

    print("\nGENE EXPRESSION OPTIMIZATION")
    print("--------------------------------")

    for generation in range(GENERATIONS):

        population.sort(key=fitness)

        current_best = population[0]

        if best_gene is None or fitness(current_best) < fitness(best_gene):
            best_gene = current_best[:]

        print(
            "Generation:", generation + 1,
            "| Best Fitness:", round(fitness(best_gene), 7),
            "| Expression:",
            show_expression(decode(best_gene))
        )

        # Preserve best chromosome
        new_population = [best_gene[:]]

        while len(new_population) < POPULATION_SIZE:

            parent1 = selection(population)
            parent2 = selection(population)

            child1, child2 = crossover(
                parent1, parent2
            )

            child1 = mutation(child1)
            child2 = mutation(child2)

            new_population.append(child1)

            if len(new_population) < POPULATION_SIZE:
                new_population.append(child2)

        population = new_population

    return best_gene


# STEP 13: RUN OPTIMIZATION

best_gene = optimize()

best_tree = decode(best_gene)


# STEP 14: TRAINING RESULTS

print("\nOPTIMIZED GENE")
print("--------------------------------")

print("Best Chromosome:", best_gene)

print("Best Expression:",
      show_expression(best_tree))

print("Training Fitness:", fitness(best_gene))


# STEP 15: STOCK PRICE PREDICTION

print("\nSTOCK MARKET PREDICTION")
print("--------------------------------")

total_error = 0

for i in range(len(X_test)):

    predicted_return = calculate(
        best_tree, X_test[i]
    )

    # Current day's close is the base price
    current_close = stock_data[split+i+1][3]

    predicted_price = current_close * (
        1 + predicted_return
    )

    actual_price = stock_data[split+i+2][3]

    error = abs(predicted_price - actual_price)

    total_error += error

    print("\nTest Day:", i+1)

    print("Current Closing Price:", current_close)

    print("Predicted Next Closing Price:",
          round(predicted_price, 2))

    print("Actual Next Closing Price:",
          actual_price)

    print("Prediction Error:",
          round(error, 2))


# STEP 16: FINAL PERFORMANCE

if len(X_test) > 0:

    mae = total_error / len(X_test)

    print("\nFINAL PERFORMANCE")
    print("--------------------------------")

    print("Mean Absolute Error:",
          round(mae, 4))

    print("Number of Test Samples:",
          len(X_test))

print("\nOPTIMIZATION COMPLETED")
