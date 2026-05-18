"""
Generate synthetic dataset for education-business matching

This script generates 10,000 candidate-vacancy pairs with:
- 40 features (25 candidate + 15 vacancy)
- Binary labels (match/no match)
- Realistic distributions based on Ukrainian IT market
"""

import numpy as np
import pandas as pd
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))

from utils.helpers import set_seed, load_config, calculate_ees


def generate_candidate(candidate_id: int, config: dict) -> dict:
    """Generate one candidate with realistic features"""
    
    # Demographics
    age = np.random.randint(20, 35)
    
    # Education
    education_level = np.random.choice([1, 2], p=[0.7, 0.3])  # 1=Bachelor, 2=Master
    gpa = np.clip(np.random.normal(75, 10), 60, 100)
    university_rank = np.random.randint(1, 101)
    
    # Experience
    internships_count = np.random.poisson(1.5)  # Average 1.5 internships
    projects_count = np.random.poisson(2.5)  # Average 2.5 projects
    years_experience = np.random.lognormal(0.3, 0.5)  # Log-normal distribution
    
    # Blockchain and endorsements
    blockchain_verified = np.random.choice([0, 1], p=[0.5, 0.5])
    endorsements_count = np.random.poisson(3) if blockchain_verified else np.random.poisson(1)
    tokens_earned = endorsements_count * 100 + internships_count * 100
    
    # GitHub activity
    github_stars = np.random.poisson(30) if np.random.rand() < 0.3 else 0
    github_commits = np.random.poisson(80) if github_stars > 0 else 0
    publications_count = 1 if np.random.rand() < 0.05 else 0
    
    # Skills (levels 0-5, 0=don't know)
    skills_count = np.random.poisson(8)
    skills = {
        'Python': np.random.choice([0, 3, 4, 5], p=[0.3, 0.2, 0.3, 0.2]),
        'Java': np.random.choice([0, 2, 3, 4], p=[0.5, 0.2, 0.2, 0.1]),
        'JavaScript': np.random.choice([0, 2, 3, 4], p=[0.4, 0.3, 0.2, 0.1]),
        'SQL': np.random.choice([0, 3, 4], p=[0.2, 0.4, 0.4]),
        'ML': np.random.choice([0, 2, 3], p=[0.6, 0.3, 0.1]),
        'Docker': np.random.choice([0, 2, 3], p=[0.5, 0.3, 0.2]),
        'Git': np.random.choice([0, 3, 4, 5], p=[0.1, 0.3, 0.4, 0.2]),
        'React': np.random.choice([0, 2, 3, 4], p=[0.6, 0.2, 0.15, 0.05])
    }
    
    # English level (1=A1 to 6=C2)
    english_level = np.random.choice([3, 4, 5], p=[0.3, 0.5, 0.2])  # Mostly B1-C1
    
    # Calculate EES using nonlinear model
    experiences = []
    for _ in range(internships_count):
        experiences.append({
            'type': 'internship',
            'duration_months': np.random.randint(1, 4),
            'intensity': 0.8,
            'years_ago': np.random.uniform(0, 2)
        })
    for _ in range(projects_count):
        experiences.append({
            'type': 'university_project',
            'duration_months': np.random.randint(2, 6),
            'intensity': 0.5,
            'years_ago': np.random.uniform(0, 1)
        })
    
    skill_names = [k for k, v in skills.items() if v > 0]
    ees_score = calculate_ees(experiences, endorsements_count, skill_names, config)
    
    return {
        'candidate_id': f'CAND_{candidate_id:05d}',
        'candidate_age': age,
        'candidate_education_level': education_level,
        'candidate_gpa': gpa,
        'candidate_university_rank': university_rank,
        'candidate_years_experience': years_experience,
        'candidate_ees_score': ees_score,
        'candidate_internships_count': internships_count,
        'candidate_projects_count': projects_count,
        'candidate_endorsements_count': endorsements_count,
        'candidate_blockchain_verified': blockchain_verified,
        'candidate_tokens_earned': tokens_earned,
        'candidate_github_stars': github_stars,
        'candidate_github_commits': github_commits,
        'candidate_publications_count': publications_count,
        'candidate_skills_count': skills_count,
        'candidate_skill_Python': skills['Python'],
        'candidate_skill_Java': skills['Java'],
        'candidate_skill_JavaScript': skills['JavaScript'],
        'candidate_skill_SQL': skills['SQL'],
        'candidate_skill_ML': skills['ML'],
        'candidate_skill_Docker': skills['Docker'],
        'candidate_skill_Git': skills['Git'],
        'candidate_skill_React': skills['React'],
        'candidate_english_level': english_level
    }


def generate_vacancy(vacancy_id: int) -> dict:
    """Generate one vacancy with realistic requirements"""
    
    # Position level
    position_level = np.random.choice([1, 2, 3], p=[0.4, 0.4, 0.2])  # Junior/Middle/Senior
    
    # Salary (in UAH)
    if position_level == 1:  # Junior
        salary_min = np.random.randint(20000, 35000)
        salary_max = salary_min + np.random.randint(10000, 20000)
    elif position_level == 2:  # Middle
        salary_min = np.random.randint(45000, 70000)
        salary_max = salary_min + np.random.randint(20000, 40000)
    else:  # Senior
        salary_min = np.random.randint(90000, 130000)
        salary_max = salary_min + np.random.randint(30000, 70000)
    
    # Required experience (years)
    if position_level == 1:
        required_experience = np.random.uniform(0.5, 1.5)
    elif position_level == 2:
        required_experience = np.random.uniform(2.0, 4.0)
    else:
        required_experience = np.random.uniform(4.0, 7.0)
    
    # Company characteristics
    company_size = np.random.choice([1, 2, 3], p=[0.2, 0.5, 0.3])  # Startup/Medium/Large
    company_type = np.random.choice([1, 2, 3], p=[0.3, 0.5, 0.2])  # Product/Outsource/Service
    remote_allowed = np.random.choice([0, 1], p=[0.3, 0.7])
    
    # Required skills
    skills_count = np.random.randint(4, 8)
    required_skills = {
        'Python': 1 if np.random.rand() < 0.5 else 0,
        'Java': 1 if np.random.rand() < 0.3 else 0,
        'JavaScript': 1 if np.random.rand() < 0.4 else 0,
        'SQL': 1 if np.random.rand() < 0.6 else 0,
        'ML': 1 if np.random.rand() < 0.2 else 0,
        'Docker': 1 if np.random.rand() < 0.4 else 0
    }
    
    return {
        'vacancy_id': f'VAC_{vacancy_id:04d}',
        'vacancy_position_level': position_level,
        'vacancy_salary_min': salary_min,
        'vacancy_salary_max': salary_max,
        'vacancy_required_experience': required_experience,
        'vacancy_company_size': company_size,
        'vacancy_company_type': company_type,
        'vacancy_remote_allowed': remote_allowed,
        'vacancy_skills_count': skills_count,
        'vacancy_skill_Python': required_skills['Python'],
        'vacancy_skill_Java': required_skills['Java'],
        'vacancy_skill_JavaScript': required_skills['JavaScript'],
        'vacancy_skill_SQL': required_skills['SQL'],
        'vacancy_skill_ML': required_skills['ML'],
        'vacancy_skill_Docker': required_skills['Docker']
    }


def calculate_match_probability(candidate: dict, vacancy: dict) -> float:
    """
    Calculate match probability based on multiple factors
    This is the ground truth logic for label generation
    """
    prob = 0.5  # Base probability
    
    # Factor 1: Experience match (most important!)
    if candidate['candidate_ees_score'] >= vacancy['vacancy_required_experience']:
        prob += 0.25
    elif candidate['candidate_ees_score'] >= vacancy['vacancy_required_experience'] * 0.8:
        prob += 0.15  # 80% of required is okay
    else:
        prob -= 0.10  # Significant gap
    
    # Factor 2: Skills match
    candidate_skills = [
        candidate['candidate_skill_Python'],
        candidate['candidate_skill_Java'],
        candidate['candidate_skill_JavaScript'],
        candidate['candidate_skill_SQL'],
        candidate['candidate_skill_ML'],
        candidate['candidate_skill_Docker']
    ]
    vacancy_skills = [
        vacancy['vacancy_skill_Python'],
        vacancy['vacancy_skill_Java'],
        vacancy['vacancy_skill_JavaScript'],
        vacancy['vacancy_skill_SQL'],
        vacancy['vacancy_skill_ML'],
        vacancy['vacancy_skill_Docker']
    ]
    
    # Check how many required skills the candidate has
    matches = sum(1 for c, v in zip(candidate_skills, vacancy_skills) 
                  if v == 1 and c >= 3)  # Has skill at level 3+
    required = sum(vacancy_skills)
    
    if required > 0:
        skill_match_ratio = matches / required
        if skill_match_ratio >= 0.8:
            prob += 0.20
        elif skill_match_ratio >= 0.6:
            prob += 0.10
        elif skill_match_ratio < 0.4:
            prob -= 0.15
    
    # Factor 3: Endorsements (blockchain verification)
    if candidate['candidate_blockchain_verified'] == 1:
        prob += 0.08
    if candidate['candidate_endorsements_count'] > 3:
        prob += 0.07
    
    # Factor 4: Education quality
    if candidate['candidate_gpa'] > 85:
        prob += 0.05
    if candidate['candidate_university_rank'] < 20:
        prob += 0.05
    
    # Factor 5: Additional factors
    if candidate['candidate_github_commits'] > 50:
        prob += 0.03
    if candidate['candidate_english_level'] >= 4:  # B2+
        prob += 0.03
    
    # Clip to [0, 1]
    prob = np.clip(prob, 0.0, 1.0)
    
    return prob


def generate_dataset(num_samples: int, config: dict, seed: int = 42) -> pd.DataFrame:
    """
    Generate complete dataset with candidate-vacancy pairs
    
    Args:
        num_samples: Number of pairs to generate
        config: Configuration dictionary
        seed: Random seed
        
    Returns:
        DataFrame with all features and labels
    """
    set_seed(seed)
    
    print(f"Generating {num_samples} synthetic samples...")
    
    # Generate candidates and vacancies
    num_candidates = min(num_samples, 2000)
    num_vacancies = min(num_samples, 1500)
    
    print(f"Creating {num_candidates} candidates...")
    candidates = [generate_candidate(i, config) for i in range(num_candidates)]
    
    print(f"Creating {num_vacancies} vacancies...")
    vacancies = [generate_vacancy(i) for i in range(num_vacancies)]
    
    # Create pairs
    print(f"Creating {num_samples} candidate-vacancy pairs...")
    data = []
    
    for _ in range(num_samples):
        # Randomly select candidate and vacancy
        candidate = np.random.choice(candidates)
        vacancy = np.random.choice(vacancies)
        
        # Calculate match probability
        match_prob = calculate_match_probability(candidate, vacancy)
        
        # Generate label (with some randomness)
        threshold = 0.6  # Probability threshold for match
        match_label = 1 if match_prob > threshold else 0
        
        # Combine features
        row = {**candidate, **vacancy}
        row['match_label'] = match_label
        row['match_score'] = match_prob
        
        data.append(row)
    
    df = pd.DataFrame(data)
    
    print(f"✅ Generated {len(df)} samples")
    print(f"   Class distribution: {df['match_label'].value_counts().to_dict()}")
    
    return df


def main():
    """Main function to generate and save dataset"""
    
    # Load configuration
    config = load_config('configs/config.yaml')
    
    # Generate full dataset
    print("\n" + "="*60)
    print("GENERATING SYNTHETIC DATASET")
    print("="*60 + "\n")
    
    full_dataset = generate_dataset(
        num_samples=config['dataset']['total_samples'],
        config=config,
        seed=config['random_seed']
    )
    
    # Split into train/val/test
    from sklearn.model_selection import train_test_split
    
    print("\nSplitting into train/val/test...")
    
    # First split: train+val vs test
    train_val, test = train_test_split(
        full_dataset,
        test_size=config['dataset']['test_size'],
        stratify=full_dataset['match_label'],
        random_state=config['random_seed']
    )
    
    # Second split: train vs val
    train, val = train_test_split(
        train_val,
        test_size=config['dataset']['val_size'],
        stratify=train_val['match_label'],
        random_state=config['random_seed']
    )
    
    print(f"\n✅ Split complete:")
    print(f"   Train: {len(train)} samples")
    print(f"   Val:   {len(val)} samples")
    print(f"   Test:  {len(test)} samples")
    
    # Save to CSV
    output_dir = Path('data/processed/tabular')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    train.to_csv(output_dir / 'train.csv', index=False)
    val.to_csv(output_dir / 'validation.csv', index=False)
    test.to_csv(output_dir / 'test.csv', index=False)
    
    print(f"\n✅ Saved datasets to {output_dir}/")
    print(f"   - train.csv ({len(train)} rows)")
    print(f"   - validation.csv ({len(val)} rows)")
    print(f"   - test.csv ({len(test)} rows)")
    
    # Statistics
    print("\n" + "="*60)
    print("DATASET STATISTICS")
    print("="*60)
    print(f"\nTrain set:")
    print(f"  Match distribution: {train['match_label'].value_counts().to_dict()}")
    print(f"  Mean EES: {train['candidate_ees_score'].mean():.2f}")
    print(f"  Mean endorsements: {train['candidate_endorsements_count'].mean():.2f}")
    
    print(f"\nValidation set:")
    print(f"  Match distribution: {val['match_label'].value_counts().to_dict()}")
    
    print(f"\nTest set:")
    print(f"  Match distribution: {test['match_label'].value_counts().to_dict()}")
    
    print("\n✅ Dataset generation complete!")


if __name__ == '__main__':
    main()
