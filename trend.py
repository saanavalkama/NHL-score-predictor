import pandas as pd

if __name__ == "__main__":

    df = pd.read_csv('GameData.csv')
    df.reset_index(drop=True, inplace=True)

    # Drop the 'Unnamed: 0' column if it exists
    if 'Unnamed: 0' in df.columns:
        df.drop(columns=['Unnamed: 0'], inplace=True)


    #def for calculating trend for a single team 
    def calculate_five_game_trend(game_df, team, date):
        
        recent_games = game_df[((game_df['Home Team'] == team) | (game_df['Away Team'] == team)) & (game_df['Date'] < date)]
        five_recent_games = recent_games.sort_values(by='Date').tail(5)
        num_games = len(five_recent_games)

        print(five_recent_games)
        
        gf_sum, ga_sum, xgf_sum, scf_sum, cf_sum, sv_sum, sum_points = 0, 0, 0, 0, 0, 0, 0

        for _, game in five_recent_games.iterrows():
            if game['Home Team'] == team:
                gf_sum += game['Home GF']
                ga_sum += game['Home GA']
                xgf_sum += game['Home xGF%']
                scf_sum += game['Home SCF%']
                cf_sum += game['Home CF%']
                sv_sum += game['Home SV%']
                if game['Result'] == 1:
                    sum_points += 2
            elif game['Away Team'] == team:
                gf_sum += game['Away GF']
                ga_sum += game['Away GA']
                xgf_sum += game['Away xGF%']
                scf_sum += game['Away SCF%']
                cf_sum += game['Away CF%']
                sv_sum += game['Away SV%']
                if game['Result'] == 0:  
                    sum_points += 2

            if game['Status'] in ['OT', 'SO']:
                if game['Home Team'] == team and game['Result'] == 0:
                    sum_points += 1  
                elif game['Away Team'] == team and game['Result'] == 1:
                    sum_points += 1
    
        # Calculate the averages (divide by number of games, handle divide by zero)
        
        if num_games > 0:
            avg_gf = gf_sum / num_games
            avg_ga = ga_sum / num_games
            avg_xgf = xgf_sum / num_games
            avg_scf = scf_sum / num_games
            avg_cf = cf_sum / num_games
            avg_sv = sv_sum / num_games
            avg_points = sum_points / num_games
            
        else:
            gf_sum, ga_sum, xgf_sum, scf_sum, cf_sum, sv_sum, sum_points = 0, 0, 0, 0, 0, 0, 0

        print(avg_points)

        return [avg_gf,avg_ga,avg_xgf,avg_scf,avg_cf,avg_sv, avg_points]

    print(calculate_five_game_trend(df,'Chicago Blackhawks','2024-10-22'))
    
    