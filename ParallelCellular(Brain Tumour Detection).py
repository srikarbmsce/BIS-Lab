
# BRAIN TUMOUR DETECTION USING
# PARALLEL CELLULAR AUTOMATON ALGORITHM

# Step 1: Create sample MRI image

image = [
    [0,0,0,0],[0,1,1,0],[0,1,1,0],[0,0,0,0]
]

rows = len(image)
cols = len(image[0])

# Step 2: Initialize cellular states

cells = []

for i in range(rows):
    cells.append(image[i][:])


# Step 3: Cellular automaton function

def cellular_rule(cells, image, i, j):

    neighbours = 0

    for x in range(i-1, i+2):
        for y in range(j-1, j+2):

            if x != i or y != j:
                neighbours += cells[x][y]

    if image[i][j] == 1 and neighbours >= 2:
        return 1

    else:
        return 0


# Step 4: Parallel cellular processing

def parallel_cellular_algorithm(cells, image, iterations):

    rows = len(cells)
    cols = len(cells[0])

    for t in range(iterations):

        new_cells = [
            [0 for j in range(cols)]
            for i in range(rows)
        ]

        # Independent cell updates
        # All cells use the previous iteration

        for i in range(1, rows-1):
            for j in range(1, cols-1):

                new_cells[i][j] = cellular_rule(
                    cells, image, i, j
                )

        cells = new_cells

    return cells


# Step 5: Execute algorithm

result = parallel_cellular_algorithm(
    cells, image, 5
)


# Step 6: Display original MRI image

print("\nORIGINAL MRI IMAGE\n")

for row in image:
    for value in row:
        print(value, end=" ")

    print()


# Step 7: Display tumour detection result

print("\nTUMOUR DETECTION RESULT\n")

for row in result:
    for value in row:
        print(value, end=" ")

    print()


# Step 8: Calculate suspected tumour area

tumour_cells = 0

for i in range(rows):
    for j in range(cols):

        if result[i][j] == 1:
            tumour_cells += 1


print("\nRESULT ANALYSIS")

print("Total Cells:", rows * cols)

print("Suspected Tumour Cells:", tumour_cells)

percentage = (
    tumour_cells / (rows * cols)
) * 100

print("Suspected Region Percentage:", percentage, "%")


if tumour_cells > 0:
    print("Suspected abnormal region detected")
else:
    print("No abnormal region detected")
