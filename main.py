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

# 한글과 공백을 제외한 모든 문자를 제거하는 정규표현식 패턴입니다.
# ^는 제외를 의미하고, ㄱ-ㅎㅏ-ㅣ가-힣은 한글 범위를 의미합니다.
clean_text = re.sub(r"[^ㄱ-ㅎㅏ-ㅣ가-힣\s]", " ", text)

# 여러 개의 공백을 하나의 공백으로 정리합니다.
clean_text = re.sub(r"\s+", " ", clean_text).strip()

# --------------------------------------------
# 3. Okt 형태소 분석기 생성
# --------------------------------------------

# Okt 객체를 생성합니다.
# Okt는 한국어 문장에서 명사, 동사, 형용사 등을 분리할 수 있습니다.
okt = Okt()

# --------------------------------------------
# 4. 명사 추출 및 불용어 제거
# --------------------------------------------

# nouns() 함수는 문장에서 명사만 추출합니다.
nouns = okt.nouns(clean_text)

# 한 글자 단어는 의미가 약한 경우가 많기 때문에 두 글자 이상만 남깁니다.
nouns = [word for word in nouns if len(word) > 1]

# ==========================================
# 5. 단어 빈도 계산
# ==========================================
word_counts = Counter(nouns)
top_20_words = word_counts.most_common(20)

# --------------------------------------------
# 6. 단어를 숫자 ID로 변환
# --------------------------------------------

# 중복을 제거한 단어 목록을 정렬하여 vocabulary를 만듭니다.
vocab = sorted(set(nouns))

# 단어를 숫자 인덱스로 바꾸기 위한 딕셔너리를 만듭니다.
word_to_id = {word: idx for idx, word in enumerate(vocab)}

# 각 명사를 숫자 ID로 변환합니다.
word_ids = [word_to_id[word] for word in nouns if word in word_to_id]

# 숫자 ID 리스트를 PyTorch 텐서로 변환합니다.
word_tensor = torch.tensor(word_ids, dtype=torch.long)


# --------------------------------------------
# 6. PyTorch로 단어 빈도 계산
# --------------------------------------------

# torch.bincount()는 각 숫자 ID가 몇 번 나왔는지 계산합니다.
word_counts_tensor = torch.bincount(word_tensor)

# PyTorch 텐서를 파이썬 딕셔너리 형태로 변환합니다.
word_freq = {
    vocab[i]: int(word_counts_tensor[i].item())
    for i in range(len(vocab))
}

# 빈도수가 높은 순서대로 정렬합니다.
word_freq = dict(sorted(word_freq.items(), key=lambda x: x[1], reverse=True))


# --------------------------------------------
# 7. pandas로 상위 단어 확인
# --------------------------------------------

# 단어 빈도 딕셔너리를 pandas Series로 변환합니다.
freq_series = pd.Series(word_freq)

# --------------------------------------------
# 8. 한글 폰트 경로 설정
# --------------------------------------------


# Colab에서는 별도 한글 폰트 설치가 필요할 수 있습니다.
font_path = "C:/Windows/Fonts/malgun.ttf"

# --------------------------------------------
# 9. 워드 클라우드 생성
# --------------------------------------------

# WordCloud 객체를 생성합니다.
wordcloud = WordCloud(
    font_path=font_path,        # 한글 깨짐 방지를 위한 폰트 경로
    width=900,                  # 워드 클라우드 이미지 너비
    height=600,                 # 워드 클라우드 이미지 높이
    background_color="white",   # 배경색
    max_words=100               # 최대 표시 단어 수
).generate_from_frequencies(word_freq)


# --------------------------------------------
# 10. 워드 클라우드 출력
# --------------------------------------------

# 그래프 크기를 설정합니다.
plt.figure(figsize=(12, 8))

# 워드 클라우드 이미지를 화면에 표시합니다.
plt.imshow(wordcloud, interpolation="bilinear")

# 축 눈금을 제거합니다.
plt.axis("off")

# 제목을 설정합니다.
plt.title("PyTorch 기반 단어 빈도 워드 클라우드", fontsize=18)

# 그래프를 출력합니다.
plt.show()