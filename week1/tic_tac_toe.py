import pygame
import numpy as np
import sys
import math
from enum import Enum
from typing import Tuple, Optional, List
import random

class GameMode(Enum):
    PLAYER_VS_PLAYER = 1
    PLAYER_VS_AI = 2

class Player(Enum):
    X = 1
    O = 2

class GameState(Enum):
    PLAYING = 1
    X_WINS = 2
    O_WINS = 3
    DRAW = 4

class TicTacToeGame:
    def __init__(self):
        pygame.init()
        
        # Constants
        self.WINDOW_SIZE = 600
        self.GRID_SIZE = 3
        self.CELL_SIZE = self.WINDOW_SIZE // self.GRID_SIZE
        self.LINE_WIDTH = 5
        self.SYMBOL_WIDTH = 15
        
        # Colors
        self.WHITE = (255, 255, 255)
        self.BLACK = (0, 0, 0)
        self.GRAY = (128, 128, 128)
        self.BLUE = (0, 100, 200)
        self.RED = (200, 0, 0)
        self.GREEN = (0, 200, 0)
        self.LIGHT_BLUE = (173, 216, 230)
        self.DARK_BLUE = (0, 50, 100)
        
        # Initialize pygame
        self.screen = pygame.display.set_mode((self.WINDOW_SIZE, self.WINDOW_SIZE + 100))
        pygame.display.set_caption("Advanced Tic Tac Toe")
        self.clock = pygame.time.Clock()
        self.font_large = pygame.font.Font(None, 48)
        self.font_medium = pygame.font.Font(None, 36)
        self.font_small = pygame.font.Font(None, 24)
        
        # Game state
        self.reset_game()
        self.game_mode = GameMode.PLAYER_VS_AI
        self.animation_progress = {}
        
    def reset_game(self):
        """Reset the game to initial state"""
        self.board = np.zeros((self.GRID_SIZE, self.GRID_SIZE), dtype=int)
        self.current_player = Player.X
        self.game_state = GameState.PLAYING
        self.winner_line = None
        self.animation_progress = {}
        
    def get_empty_cells(self) -> List[Tuple[int, int]]:
        """Get list of empty cells"""
        empty_cells = []
        for row in range(self.GRID_SIZE):
            for col in range(self.GRID_SIZE):
                if self.board[row][col] == 0:
                    empty_cells.append((row, col))
        return empty_cells
    
    def check_winner(self) -> GameState:
        """Check if there's a winner or draw"""
        # Check rows
        for row in range(self.GRID_SIZE):
            if self.board[row][0] == self.board[row][1] == self.board[row][2] != 0:
                self.winner_line = ('row', row)
                return GameState.X_WINS if self.board[row][0] == 1 else GameState.O_WINS
        
        # Check columns
        for col in range(self.GRID_SIZE):
            if self.board[0][col] == self.board[1][col] == self.board[2][col] != 0:
                self.winner_line = ('col', col)
                return GameState.X_WINS if self.board[0][col] == 1 else GameState.O_WINS
        
        # Check diagonals
        if self.board[0][0] == self.board[1][1] == self.board[2][2] != 0:
            self.winner_line = ('diag', 0)
            return GameState.X_WINS if self.board[0][0] == 1 else GameState.O_WINS
        
        if self.board[0][2] == self.board[1][1] == self.board[2][0] != 0:
            self.winner_line = ('diag', 1)
            return GameState.X_WINS if self.board[0][2] == 1 else GameState.O_WINS
        
        # Check for draw
        if len(self.get_empty_cells()) == 0:
            return GameState.DRAW
        
        return GameState.PLAYING
    
    def minimax(self, board: np.ndarray, depth: int, is_maximizing: bool, alpha: float = -math.inf, beta: float = math.inf) -> int:
        """Minimax algorithm with alpha-beta pruning for AI"""
        # Create temporary game state to check winner
        temp_board = self.board.copy()
        self.board = board
        result = self.check_winner()
        self.board = temp_board
        
        if result == GameState.O_WINS:
            return 10 - depth
        elif result == GameState.X_WINS:
            return depth - 10
        elif result == GameState.DRAW:
            return 0
        
        if is_maximizing:  # AI (O) turn
            max_eval = -math.inf
            for row in range(self.GRID_SIZE):
                for col in range(self.GRID_SIZE):
                    if board[row][col] == 0:
                        board[row][col] = 2  # O
                        eval_score = self.minimax(board, depth + 1, False, alpha, beta)
                        board[row][col] = 0
                        max_eval = max(max_eval, eval_score)
                        alpha = max(alpha, eval_score)
                        if beta <= alpha:
                            break
            return max_eval
        else:  # Player (X) turn
            min_eval = math.inf
            for row in range(self.GRID_SIZE):
                for col in range(self.GRID_SIZE):
                    if board[row][col] == 0:
                        board[row][col] = 1  # X
                        eval_score = self.minimax(board, depth + 1, True, alpha, beta)
                        board[row][col] = 0
                        min_eval = min(min_eval, eval_score)
                        beta = min(beta, eval_score)
                        if beta <= alpha:
                            break
            return min_eval
    
    def get_ai_move(self) -> Tuple[int, int]:
        """Get the best move for AI using minimax"""
        best_score = -math.inf
        best_move = None
        
        # Add some randomness for easier difficulty
        if random.random() < 0.1:  # 10% chance of random move
            empty_cells = self.get_empty_cells()
            return random.choice(empty_cells)
        
        board_copy = self.board.copy()
        for row in range(self.GRID_SIZE):
            for col in range(self.GRID_SIZE):
                if board_copy[row][col] == 0:
                    board_copy[row][col] = 2  # O
                    score = self.minimax(board_copy, 0, False)
                    board_copy[row][col] = 0
                    
                    if score > best_score:
                        best_score = score
                        best_move = (row, col)
        
        return best_move if best_move else self.get_empty_cells()[0]
    
    def make_move(self, row: int, col: int) -> bool:
        """Make a move if valid"""
        if self.board[row][col] == 0 and self.game_state == GameState.PLAYING:
            self.board[row][col] = self.current_player.value
            self.animation_progress[(row, col)] = 0
            self.game_state = self.check_winner()
            
            if self.game_state == GameState.PLAYING:
                self.current_player = Player.O if self.current_player == Player.X else Player.X
            
            return True
        return False
    
    def get_cell_from_mouse(self, pos: Tuple[int, int]) -> Optional[Tuple[int, int]]:
        """Get grid cell from mouse position"""
        x, y = pos
        if 0 <= y < self.WINDOW_SIZE:
            row = y // self.CELL_SIZE
            col = x // self.CELL_SIZE
            if 0 <= row < self.GRID_SIZE and 0 <= col < self.GRID_SIZE:
                return (row, col)
        return None
    
    def draw_grid(self):
        """Draw the game grid"""
        self.screen.fill(self.WHITE)
        
        # Draw grid lines
        for i in range(1, self.GRID_SIZE):
            # Vertical lines
            start_pos = (i * self.CELL_SIZE, 0)
            end_pos = (i * self.CELL_SIZE, self.WINDOW_SIZE)
            pygame.draw.line(self.screen, self.BLACK, start_pos, end_pos, self.LINE_WIDTH)
            
            # Horizontal lines
            start_pos = (0, i * self.CELL_SIZE)
            end_pos = (self.WINDOW_SIZE, i * self.CELL_SIZE)
            pygame.draw.line(self.screen, self.BLACK, start_pos, end_pos, self.LINE_WIDTH)
    
    def draw_symbols(self):
        """Draw X and O symbols with animations"""
        for row in range(self.GRID_SIZE):
            for col in range(self.GRID_SIZE):
                if self.board[row][col] != 0:
                    center_x = col * self.CELL_SIZE + self.CELL_SIZE // 2
                    center_y = row * self.CELL_SIZE + self.CELL_SIZE // 2
                    
                    # Animation progress
                    if (row, col) in self.animation_progress:
                        self.animation_progress[(row, col)] = min(1.0, self.animation_progress[(row, col)] + 0.1)
                        progress = self.animation_progress[(row, col)]
                    else:
                        progress = 1.0
                    
                    if self.board[row][col] == 1:  # X
                        size = int(self.CELL_SIZE * 0.3 * progress)
                        # Draw X
                        start1 = (center_x - size, center_y - size)
                        end1 = (center_x + size, center_y + size)
                        start2 = (center_x + size, center_y - size)
                        end2 = (center_x - size, center_y + size)
                        
                        pygame.draw.line(self.screen, self.BLUE, start1, end1, self.SYMBOL_WIDTH)
                        pygame.draw.line(self.screen, self.BLUE, start2, end2, self.SYMBOL_WIDTH)
                    
                    elif self.board[row][col] == 2:  # O
                        radius = int(self.CELL_SIZE * 0.3 * progress)
                        pygame.draw.circle(self.screen, self.RED, (center_x, center_y), radius, self.SYMBOL_WIDTH)
    
    def draw_winner_line(self):
        pass
        # """Draw line through winning combination"""
        # if self.winner_line is None:
        #     return
        
        # line_type, index = self.winner_line
        
        # if line_type == 'row':
        #     start_pos = (0, index * self.CELL_SIZE + self.CELL_SIZE // 2)
        #     end_pos = (self.WINDOW_SIZE, index * self.CELL_SIZE + self.CELL_SIZE // 2)
        # elif line_type == 'col':
        #     start_pos = (index * self.CELL_SIZE + self.CELL_SIZE // 2, 0)
        #     end_pos = (index * self.CELL_SIZE + self.CELL_SIZE // 2, self.WINDOW_SIZE)
        # elif line_type == 'diag' and index == 0:
        #     start_pos = (0, 0)
        #     end_pos = (self.WINDOW_SIZE, self.WINDOW_SIZE)
        # else:  # diag and index == 1
        #     start_pos = (self.WINDOW_SIZE, 0)
        #     end_pos = (0, self.WINDOW_SIZE)
        
        # # Draw winner line in purple color instead of green
        # PURPLE = (128, 0, 128)
        # pygame.draw.line(self.screen, PURPLE, start_pos, end_pos, self.LINE_WIDTH * 2)
    
    def draw_status(self):
        """Draw game status and controls"""
        status_y = self.WINDOW_SIZE + 10
        
        # Game status
        if self.game_state == GameState.PLAYING:
            if self.current_player == Player.X:
                text = "Player X's turn"
                color = self.BLUE
            else:
                if self.game_mode == GameMode.PLAYER_VS_AI:
                    text = "AI (O) thinking..."
                    color = self.RED
                else:
                    text = "Player O's turn"
                    color = self.RED
        elif self.game_state == GameState.X_WINS:
            text = "Player X Wins!"
            color = self.BLUE
        elif self.game_state == GameState.O_WINS:
            if self.game_mode == GameMode.PLAYER_VS_AI:
                text = "AI Wins!"
            else:
                text = "Player O Wins!"
            color = self.RED
        else:  # DRAW
            text = "It's a Draw!"
            color = self.GRAY
        
        status_surface = self.font_medium.render(text, True, color)
        self.screen.blit(status_surface, (10, status_y))
        
        # Controls
        controls_text = "R: Reset | M: Change Mode | ESC: Quit"
        controls_surface = self.font_small.render(controls_text, True, self.BLACK)
        self.screen.blit(controls_surface, (10, status_y + 40))
        
        # Mode display
        mode_text = f"Mode: {'vs AI' if self.game_mode == GameMode.PLAYER_VS_AI else 'vs Player'}"
        mode_surface = self.font_small.render(mode_text, True, self.DARK_BLUE)
        self.screen.blit(mode_surface, (10, status_y + 65))
    
    def handle_ai_move(self):
        """Handle AI move"""
        if (self.current_player == Player.O and 
            self.game_mode == GameMode.PLAYER_VS_AI and 
            self.game_state == GameState.PLAYING):
            
            ai_move = self.get_ai_move()
            self.make_move(ai_move[0], ai_move[1])
    
    def run(self):
        """Main game loop"""
        running = True
        
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_r:
                        self.reset_game()
                    elif event.key == pygame.K_m:
                        self.game_mode = (GameMode.PLAYER_VS_PLAYER 
                                        if self.game_mode == GameMode.PLAYER_VS_AI 
                                        else GameMode.PLAYER_VS_AI)
                        self.reset_game()
                
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    if event.button == 1:  # Left click
                        cell = self.get_cell_from_mouse(event.pos)
                        if cell and self.current_player == Player.X:
                            self.make_move(cell[0], cell[1])
            
            # Handle AI move
            self.handle_ai_move()
            
            # Draw everything
            self.draw_grid()
            self.draw_symbols()
            self.draw_winner_line()
            self.draw_status()
            
            pygame.display.flip()
            self.clock.tick(60)  # 60 FPS
        
        pygame.quit()
        sys.exit()

if __name__ == "__main__":
    game = TicTacToeGame()
    game.run()
