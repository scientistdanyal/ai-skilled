import numpy as np
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import random
from typing import List, Tuple, Optional
import os
from collections import defaultdict

class MLTicTacToe:
    def __init__(self):
        self.board = np.zeros(9, dtype=int)  # Flattened 3x3 board
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.game_history = []
        self.model_file = 'tic_tac_toe_model.pkl'
        self.training_data = []
        self.training_labels = []
        
        # Load existing model if available
        self.load_model()
        
        # Generate training data if model doesn't exist
        if not os.path.exists(self.model_file):
            self.generate_training_data()
            self.train_model()
    
    def reset_board(self):
        """Reset the game board"""
        self.board = np.zeros(9, dtype=int)
    
    def display_board(self):
        """Display the current board state"""
        print("\nCurrent Board:")
        print("   |   |   ")
        for i in range(3):
            row = ""
            for j in range(3):
                pos = i * 3 + j
                if self.board[pos] == 1:
                    row += " X "
                elif self.board[pos] == 2:
                    row += " O "
                else:
                    row += f" {pos+1} "
                
                if j < 2:
                    row += "|"
            
            print(row)
            if i < 2:
                print("___|___|___")
        print("   |   |   ")
    
    def get_available_moves(self) -> List[int]:
        """Get list of available moves (0-8)"""
        return [i for i in range(9) if self.board[i] == 0]
    
    def make_move(self, position: int, player: int) -> bool:
        """Make a move at given position (0-8) for given player (1 or 2)"""
        if 0 <= position < 9 and self.board[position] == 0:
            self.board[position] = player
            return True
        return False
    
    def check_winner(self) -> Optional[int]:
        """Check if there's a winner. Returns 1 for X, 2 for O, 0 for draw, None for ongoing"""
        # Define winning combinations
        wins = [
            [0, 1, 2], [3, 4, 5], [6, 7, 8],  # Rows
            [0, 3, 6], [1, 4, 7], [2, 5, 8],  # Columns
            [0, 4, 8], [2, 4, 6]              # Diagonals
        ]
        
        for combo in wins:
            if (self.board[combo[0]] == self.board[combo[1]] == 
                self.board[combo[2]] != 0):
                return self.board[combo[0]]
        
        # Check for draw
        if 0 not in self.board:
            return 0
        
        return None  # Game ongoing
    
    def board_to_features(self, board: np.ndarray) -> np.ndarray:
        """Convert board state to features for ML model"""
        features = []
        
        # Basic board state
        features.extend(board.tolist())
        
        # Advanced features
        # Count of X's and O's
        features.append(np.sum(board == 1))  # X count
        features.append(np.sum(board == 2))  # O count
        
        # Center control
        features.append(1 if board[4] == 1 else 0)  # X controls center
        features.append(1 if board[4] == 2 else 0)  # O controls center
        
        # Corner control
        corners = [0, 2, 6, 8]
        features.append(np.sum([1 for c in corners if board[c] == 1]))  # X corners
        features.append(np.sum([1 for c in corners if board[c] == 2]))  # O corners
        
        # Edge control
        edges = [1, 3, 5, 7]
        features.append(np.sum([1 for e in edges if board[e] == 1]))  # X edges
        features.append(np.sum([1 for e in edges if board[e] == 2]))  # O edges
        
        # Winning opportunities and threats
        wins = [[0, 1, 2], [3, 4, 5], [6, 7, 8], [0, 3, 6], 
                [1, 4, 7], [2, 5, 8], [0, 4, 8], [2, 4, 6]]
        
        x_threats = 0
        o_threats = 0
        x_opportunities = 0
        o_opportunities = 0
        
        for combo in wins:
            x_count = sum(1 for i in combo if board[i] == 1)
            o_count = sum(1 for i in combo if board[i] == 2)
            empty_count = sum(1 for i in combo if board[i] == 0)
            
            if x_count == 2 and empty_count == 1:
                x_opportunities += 1
            elif o_count == 2 and empty_count == 1:
                o_opportunities += 1
            elif x_count == 1 and empty_count == 2:
                x_threats += 1
            elif o_count == 1 and empty_count == 2:
                o_threats += 1
        
        features.extend([x_opportunities, o_opportunities, x_threats, o_threats])
        
        return np.array(features)
    
    def generate_training_data(self):
        """Generate training data using minimax and random games"""
        print("Generating training data...")
        
        for _ in range(1000):  # Generate 1000 games
            game_board = np.zeros(9, dtype=int)
            moves = []
            
            # Play a random game
            current_player = 1
            while True:
                available = [i for i in range(9) if game_board[i] == 0]
                if not available:
                    break
                
                # Mix of strategic and random moves
                if random.random() < 0.7:  # 70% strategic
                    move = self.get_strategic_move(game_board, current_player)
                else:  # 30% random
                    move = random.choice(available)
                
                moves.append((game_board.copy(), move))
                game_board[move] = current_player
                
                # Check winner
                winner = self.check_winner_from_board(game_board)
                if winner is not None:
                    break
                
                current_player = 2 if current_player == 1 else 1
            
            # Create training data from this game
            winner = self.check_winner_from_board(game_board)
            for board_state, move in moves:
                features = self.board_to_features(board_state)
                quality = self.evaluate_move_quality(board_state, move, winner)
                self.training_data.append(features)
                self.training_labels.append(quality)
    
    def check_winner_from_board(self, board: np.ndarray) -> Optional[int]:
        """Check winner from given board state"""
        wins = [[0, 1, 2], [3, 4, 5], [6, 7, 8], [0, 3, 6], 
                [1, 4, 7], [2, 5, 8], [0, 4, 8], [2, 4, 6]]
        
        for combo in wins:
            if board[combo[0]] == board[combo[1]] == board[combo[2]] != 0:
                return board[combo[0]]
        
        if 0 not in board:
            return 0
        return None
    
    def get_strategic_move(self, board: np.ndarray, player: int) -> int:
        """Get a strategic move using simple heuristics"""
        available = [i for i in range(9) if board[i] == 0]
        
        # Check for immediate win
        for move in available:
            test_board = board.copy()
            test_board[move] = player
            if self.check_winner_from_board(test_board) == player:
                return move
        
        # Block opponent win
        opponent = 2 if player == 1 else 1
        for move in available:
            test_board = board.copy()
            test_board[move] = opponent
            if self.check_winner_from_board(test_board) == opponent:
                return move
        
        # Prefer center
        if 4 in available:
            return 4
        
        # Prefer corners
        corners = [0, 2, 6, 8]
        available_corners = [c for c in corners if c in available]
        if available_corners:
            return random.choice(available_corners)
        
        # Take any available move
        return random.choice(available)
    
    def evaluate_move_quality(self, board: np.ndarray, move: int, game_result: Optional[int]) -> int:
        """Evaluate the quality of a move (0: poor, 1: average, 2: good)"""
        # Test the move
        test_board = board.copy()
        current_player = 1 if np.sum(board == 1) == np.sum(board == 2) else 2
        test_board[move] = current_player
        
        # Immediate win is excellent
        if self.check_winner_from_board(test_board) == current_player:
            return 2
        
        # Check if move prevents opponent win
        opponent = 2 if current_player == 1 else 1
        for i in range(9):
            if test_board[i] == 0:
                opponent_test = test_board.copy()
                opponent_test[i] = opponent
                if self.check_winner_from_board(opponent_test) == opponent:
                    return 2  # Good defensive move
        
        # Center moves are generally good
        if move == 4:
            return 1
        
        # Corner moves are decent
        if move in [0, 2, 6, 8]:
            return 1
        
        return 0  # Edge moves are typically poor
    
    def train_model(self):
        """Train the ML model"""
        if self.training_data:
            print("Training ML model...")
            X = np.array(self.training_data)
            y = np.array(self.training_labels)
            self.model.fit(X, y)
            self.save_model()
            print("Model trained and saved!")
    
    def save_model(self):
        """Save the trained model"""
        with open(self.model_file, 'wb') as f:
            pickle.dump(self.model, f)
    
    def load_model(self):
        """Load existing model"""
        if os.path.exists(self.model_file):
            with open(self.model_file, 'rb') as f:
                self.model = pickle.load(f)
            print("Loaded existing ML model!")
    
    def get_ml_move(self) -> int:
        """Get AI move using ML model"""
        available_moves = self.get_available_moves()
        
        if not available_moves:
            return -1
        
        best_move = available_moves[0]
        best_score = -1
        
        # Evaluate each possible move
        for move in available_moves:
            test_board = self.board.copy()
            test_board[move] = 2  # AI is player 2 (O)
            
            features = self.board_to_features(test_board).reshape(1, -1)
            try:
                # Get prediction probability for good moves
                probabilities = self.model.predict_proba(features)[0]
                if len(probabilities) > 2:  # If model has learned good/bad moves
                    score = probabilities[2]  # Probability of good move
                else:
                    score = self.model.predict(features)[0]
            except:
                # Fallback to strategic move if ML fails
                return self.get_strategic_move(self.board, 2)
            
            if score > best_score:
                best_score = score
                best_move = move
        
        return best_move
    
    def play_game(self):
        """Main game loop"""
        print("=== Advanced Tic Tac Toe with Machine Learning AI ===")
        print("You are X, AI is O")
        print("Enter positions 1-9 to make your move")
        
        while True:
            self.reset_board()
            game_over = False
            
            while not game_over:
                self.display_board()
                
                # Human move
                while True:
                    try:
                        position = input("\nEnter your move (1-9) or 'q' to quit: ")
                        if position.lower() == 'q':
                            return
                        
                        position = int(position) - 1  # Convert to 0-8
                        if self.make_move(position, 1):  # Human is player 1 (X)
                            break
                        else:
                            print("Invalid move! Try again.")
                    except ValueError:
                        print("Please enter a number 1-9 or 'q' to quit.")
                
                # Check if human won
                winner = self.check_winner()
                if winner is not None:
                    self.display_board()
                    if winner == 1:
                        print("🎉 You win!")
                    elif winner == 2:
                        print("🤖 AI wins!")
                    else:
                        print("🤝 It's a draw!")
                    game_over = True
                    break
                
                # AI move
                print("\nAI is thinking...")
                ai_move = self.get_ml_move()
                if ai_move != -1:
                    self.make_move(ai_move, 2)  # AI is player 2 (O)
                    print(f"AI chose position {ai_move + 1}")
                
                # Check if AI won
                winner = self.check_winner()
                if winner is not None:
                    self.display_board()
                    if winner == 1:
                        print("🎉 You win!")
                    elif winner == 2:
                        print("🤖 AI wins!")
                    else:
                        print("🤝 It's a draw!")
                    game_over = True
            
            # Ask to play again
            play_again = input("\nPlay again? (y/n): ").lower()
            if play_again != 'y':
                break
        
        print("Thanks for playing!")

if __name__ == "__main__":
    game = MLTicTacToe()
    game.play_game()
