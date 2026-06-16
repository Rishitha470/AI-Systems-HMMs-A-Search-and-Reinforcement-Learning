def extract_features(state, action):
    features = []

    i, j = action

    # bias
    features.append(("bias", 1))

    # position type
    if (i, j) == (1, 1):
        features.append(("center", 1))
    elif (i, j) in [(0,0),(0,2),(2,0),(2,2)]:
        features.append(("corner", 1))
    else:
        features.append(("edge", 1))

    # simulate move
    board = [list(row) for row in state]
    board[i][j] = 1

    # win move
    if check_winner(board, 1):
        features.append(("win_move", 1))

    # block move
    board[i][j] = -1
    if check_winner(board, -1):
        features.append(("block_move", 1))

    # game stage
    empty = sum(cell == 0 for row in state for cell in row)
    features.append(("empty_cells", empty))

    return features


def reward_function(state, action, next_state):
    board = [list(row) for row in next_state]

    if check_winner(board, 1):
        return 10

    if check_winner(board, -1):
        return -10

    # small center reward
    if action == (1,1):
        return 0.5

    return 0


def epsilon_schedule(episode):
    return max(0.05, 0.3 * (0.995 ** episode))


# ---------- HELPER ----------
def check_winner(board, player):
    wins = [
        (0,1,2),(3,4,5),(6,7,8),
        (0,3,6),(1,4,7),(2,5,8),
        (0,4,8),(2,4,6)
    ]

    flat = [cell for row in board for cell in row]

    return any(flat[i] == flat[j] == flat[k] == player for i,j,k in wins)


# ---------- OPTIONAL (FOR YOUR TESTING ONLY, SAFE TO KEEP) ----------

def convert_state_to_opponent_format(state):
    flat = sum(state, ())
    new_state = []

    for v in flat:
        if v == 1:
            new_state.append("X")
        elif v == -1:
            new_state.append("O")
        else:
            new_state.append(" ")

    return new_state


def convert_action_to_env_format(action):
    return (action // 3, action % 3)


class OpponentWrapper:
    def __init__(self, opponent):
        self.opponent = opponent

    def act(self, state, actions):
        conv_state = convert_state_to_opponent_format(state)
        action = self.opponent.choose_action(conv_state)
        return convert_action_to_env_format(action)