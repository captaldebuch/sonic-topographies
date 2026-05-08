import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import os
import re

# Load datasets
df = pd.read_csv('AbuDhabi_Music_Dataset.csv')
df_video = pd.read_csv('AbuDhabi_Music_Video_Evidence.csv')

# Pre-processing main dataset
df['Regulation Mode'] = df['Regulation Mode'].str.strip()
df['Visibility Level'] = df['Visibility Level'].str.strip()
df['Category'] = df['Category'].str.strip()

sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = [12, 8]

# Create output directory for images if it doesn't exist
if not os.path.exists('visualizations'):
    os.makedirs('visualizations')

# 1. Composition of the Music Ecosystem
plt.figure(figsize=(10, 6))
category_counts = df['Category'].value_counts()
sns.barplot(x=category_counts.values, y=category_counts.index, palette='crest')
plt.title('Composition of Abu Dhabi Music Ecosystem')
plt.xlabel('Frequency')
plt.tight_layout()
plt.savefig('visualizations/ecosystem_composition.png', dpi=300)
plt.close()

# 2. Spatial Mapping of Districts
plt.figure(figsize=(10, 8))
district_counts = df['Location / District'].value_counts()
sns.barplot(x=district_counts.values, y=district_counts.index, palette='magma')
plt.title('Activity Density by Location/District')
plt.xlabel('Number of Entities/Events')
plt.tight_layout()
plt.savefig('visualizations/district_density.png', dpi=300)
plt.close()

# 3. Regulation and Visibility Correlation
plt.figure(figsize=(12, 8))
cross_tab = pd.crosstab(df['Regulation Mode'], df['Visibility Level'])
sns.heatmap(cross_tab, annot=True, cmap='YlOrRd', fmt='d')
plt.title('Regulation Mode vs. Visibility Level (Density)')
plt.tight_layout()
plt.savefig('visualizations/regulation_visibility_heatmap.png', dpi=300)
plt.close()

# 4. Key Analytical Themes
plt.figure(figsize=(12, 8))
tags_list = []
df['Analytical Tags'].dropna().apply(lambda x: tags_list.extend([t.strip() for t in x.split(',')]))
tag_counts = Counter(tags_list).most_common(20)

tag_df = pd.DataFrame(tag_counts, columns=['Tag', 'Frequency'])
sns.barplot(x='Frequency', y='Tag', data=tag_df, palette='rocket')
plt.title('Top 20 Analytical Themes in the Dataset')
plt.tight_layout()
plt.savefig('visualizations/analytical_themes.png', dpi=300)
plt.close()

# 5. Temporal Distribution
def extract_year(date_str):
    if pd.isna(date_str): return None
    years = re.findall(r'20\d{2}', str(date_str))
    return int(years[0]) if years else None

df['Year'] = df['Date or Period'].apply(extract_year)
plt.figure(figsize=(12, 6))
year_counts = df['Year'].value_counts().sort_index()
sns.lineplot(x=year_counts.index.astype(int), y=year_counts.values, marker='o', color='teal')
plt.title('Temporal Distribution of Documented Musical Activity (2015-2026)')
plt.xlabel('Year')
plt.ylabel('Number of Events/Entries')
plt.xticks(range(2015, 2027))
plt.tight_layout()
plt.savefig('visualizations/temporal_distribution.png', dpi=300)
plt.close()

# 6. Scene / Community Breakdown
plt.figure(figsize=(10, 8))
scene_counts = df['Scene / Community'].value_counts().head(15)
sns.barplot(x=scene_counts.values, y=scene_counts.index, palette='plasma')
plt.title('Top 15 Musical Scenes / Communities')
plt.xlabel('Frequency')
plt.tight_layout()
plt.savefig('visualizations/scene_distribution.png', dpi=300)
plt.close()

# 7. Regulation Mode by District
top_districts = df['Location / District'].value_counts().head(5).index
df_top_districts = df[df['Location / District'].isin(top_districts)]
plt.figure(figsize=(12, 7))
sns.countplot(data=df_top_districts, x='Location / District', hue='Regulation Mode', palette='Set3')
plt.title('Regulation Mode Distribution across Top 5 Districts')
plt.legend(title='Regulation Mode', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.savefig('visualizations/regulation_by_district.png', dpi=300)
plt.close()

# 8. Evidence Type Distribution
plt.figure(figsize=(10, 6))
evidence_counts = df['Evidence type'].fillna(df['Type of Evidence']).value_counts()
sns.barplot(x=evidence_counts.values, y=evidence_counts.index, palette='viridis')
plt.title('Distribution of Evidence Sources')
plt.xlabel('Count')
plt.tight_layout()
plt.savefig('visualizations/evidence_source_distribution.png', dpi=300)
plt.close()

# --- NEW VIDEO EVIDENCE VISUALIZATIONS ---

# 9. Video Evidence Strength Distribution
plt.figure(figsize=(8, 6))
strength_counts = df_video['Evidence_Strength'].value_counts().sort_index()
sns.barplot(x=strength_counts.index, y=strength_counts.values, palette='YlGnBu')
plt.title('Distribution of Video Evidence Strength')
plt.xlabel('Evidence Grade (A=Full, B=Clip, C=Promo, D=Informal)')
plt.ylabel('Count')
plt.tight_layout()
plt.savefig('visualizations/video_evidence_strength.png', dpi=300)
plt.close()

# 10. Video Platform Distribution
plt.figure(figsize=(8, 6))
platform_counts = df_video['Platform'].value_counts()
plt.pie(platform_counts, labels=platform_counts.index, autopct='%1.1f%%', colors=sns.color_palette('pastel'))
plt.title('Video Distribution by Platform')
plt.tight_layout()
plt.savefig('visualizations/video_platform_distribution.png', dpi=300)
plt.close()

# 11. Video Type Breakdown
plt.figure(figsize=(10, 6))
vtype_counts = df_video['Video_Type'].value_counts()
sns.barplot(x=vtype_counts.values, y=vtype_counts.index, palette='coolwarm')
plt.title('Breakdown of Video Evidence Types')
plt.xlabel('Frequency')
plt.tight_layout()
plt.savefig('visualizations/video_type_distribution.png', dpi=300)
plt.close()

# 12. Video Evidence by Scene / Community
plt.figure(figsize=(12, 8))
vscene_counts = df_video['Scene_or_Community'].value_counts().head(10)
sns.barplot(x=vscene_counts.values, y=vscene_counts.index, palette='viridis')
plt.title('Top 10 Scenes Represented in Video Evidence')
plt.xlabel('Number of Videos')
plt.tight_layout()
plt.savefig('visualizations/video_scene_distribution.png', dpi=300)
plt.close()

print("All visualizations, including new video evidence charts, have been generated.")
