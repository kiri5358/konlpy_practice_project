import os
import re
from collections import Counter
import matplotlib.pyplot as plt
from konlpy.tag import Okt
from wordcloud import WordCloud
import torch
import pdfplumber
import pandas as pd

# --------------------------------------------
# 1. 예제 텍스트 준비 - pdf에서 글자 추출
# --------------------------------------------
pdf_path = "./pdf/1_파이썬_개발환경_구축_작성방법.pdf"
text = ""

with pdfplumber.open(pdf_path) as pdf:
    target_pages = [2, 3]

    for page_num in target_pages:
        if page_num < len(pdf.pages):
            page = pdf.pages[page_num]
            text += page.extract_text() + "\n"

# --------------------------------------------
# 2. 정규표현식으로 불필요한 문자 제거
# --------------------------------------------
clean_text = re.sub(r"[^ㄱ-ㅎㅏ-ㅣ가-힣\s]", " ", text)
clean_text = re.sub(r"\s+", " ", clean_text).strip()

# --------------------------------------------
# 3. Okt 형태소 분석기 생성
# --------------------------------------------
okt = Okt()

# --------------------------------------------
# 4. 명사 추출 및 불용어 제거
# --------------------------------------------
nouns = okt.nouns(clean_text)
# 두 글자 이상만 남기기
nouns = [word for word in nouns if len(word) > 1]

# ==========================================
# 5. 단어 빈도 계산 (상위 20개 추출)
# ==========================================
word_counts = Counter(nouns)
top_20_words = word_counts.most_common(20)

# --------------------------------------------
# 6. 단어를 숫자 ID로 변환 & PyTorch Tensor 변환 (과제 필수 요구사항 반영)
# --------------------------------------------
vocab = sorted(set(nouns))
word_to_id = {word: idx for idx, word in enumerate(vocab)}
word_ids = [word_to_id[word] for word in nouns if word in word_to_id]

# 과제 요구사항: 숫자 ID 리스트를 PyTorch 텐서로 변환
word_tensor = torch.tensor(word_ids, dtype=torch.long)

# 과제 요구사항: 상위 20개 단어의 빈도(값)를 PyTorch 실수형 텐서로 변환
frequencies = [count for word, count in top_20_words]
tensor_frequencies = torch.tensor(frequencies, dtype=torch.float32)

print("PyTorch 변환 확인 (상위 20개 빈도 텐서):")
print(tensor_frequencies)

# --------------------------------------------
# 7. pandas로 상위 단어 확인
# --------------------------------------------
# 시각적으로 확인하기 좋게 상위 20개 단어와 텐서 데이터를 매핑하여 판다스 시리즈로 생성
top_20_words_only = [word for word, count in top_20_words]
freq_series = pd.Series(tensor_frequencies.numpy(), index=top_20_words_only)
print("\n--- Pandas로 확인하는 상위 20개 단어 빈도 ---")
print(freq_series)

# --------------------------------------------
# 8. 한글 폰트 경로 설정
# --------------------------------------------
font_path = "C:/Windows/Fonts/malgun.ttf"

# --------------------------------------------
# 9. 워드 클라우드 생성 (★상위 20개 단어만 나오도록 수정)
# --------------------------------------------
# 상위 20개 단어의 리스트 패키지를 파이썬 딕셔너리형태 {'단어': 빈도수} 로 변환합니다.
top_20_dict = dict(top_20_words)

# WordCloud 객체를 생성하고 딕셔너리를 주입합니다.
wordcloud = WordCloud(
    font_path=font_path,        # 한글 깨짐 방지를 위한 폰트 경로
    width=900,                  # 워드 클라우드 이미지 너비
    height=600,                 # 워드 클라우드 이미지 높이
    background_color="white",   # 배경색
    max_words=20                # 표시할 최대 단어 수를 20개로 제한
).generate_from_frequencies(top_20_dict) # 💡 텐서가 아닌 딕셔너리를 넣어주어야 에러가 나지 않습니다!

# --------------------------------------------
# 10. 워드 클라우드 출력
# --------------------------------------------
plt.figure(figsize=(12, 8))
plt.imshow(wordcloud, interpolation="bilinear")
plt.axis("off")
plt.title("PyTorch 기반 단어 빈도 워드 클라우드 (상위 20개)", fontsize=18)
plt.show()