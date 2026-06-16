GOAL_POS = {
    1:(0,0),2:(0,1),3:(0,2),
    4:(1,0),5:(1,1),6:(1,2),
    7:(2,0),8:(2,1)
}

def manhattan(state):
    dist = 0
    for idx in range(9):
        val = state[idx]
        if val != 0:
            i = idx // 3
            j = idx % 3
            gi, gj = GOAL_POS[val]
            dist += abs(i - gi) + abs(j - gj)
    return dist


def linear_conflict(state):
    conflict = 0

    # row conflicts
    for row in range(3):
        for col1 in range(3):
            idx1 = row*3 + col1
            val1 = state[idx1]
            if val1 == 0:
                continue
            gi1, gj1 = GOAL_POS[val1]

            if gi1 == row:
                for col2 in range(col1+1, 3):
                    idx2 = row*3 + col2
                    val2 = state[idx2]
                    if val2 == 0:
                        continue
                    gi2, gj2 = GOAL_POS[val2]

                    if gi2 == row and gj1 > gj2:
                        conflict += 1

    # column conflicts
    for col in range(3):
        for row1 in range(3):
            idx1 = row1*3 + col
            val1 = state[idx1]
            if val1 == 0:
                continue
            gi1, gj1 = GOAL_POS[val1]

            if gj1 == col:
                for row2 in range(row1+1, 3):
                    idx2 = row2*3 + col
                    val2 = state[idx2]
                    if val2 == 0:
                        continue
                    gi2, gj2 = GOAL_POS[val2]

                    if gj2 == col and gi1 > gi2:
                        conflict += 1

    return conflict


def heuristic(state):
    return manhattan(state) + 2 * linear_conflict(state)


def evaluate(g, h):
    return g + h