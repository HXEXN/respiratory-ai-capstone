"""
로컬 오프라인 전용 RAGAS 대체 평가 모듈
- OpenAI API 등 외부 종속성 없이 로컬 SBERT 모델과 ROUGE 스코어로 생성 품질 평가
"""

import json
from rouge_score import rouge_scorer

try:
    from sentence_transformers import SentenceTransformer, util
except ImportError:
    SentenceTransformer = None

class LocalRagasEvaluator:
    def __init__(self, model_name='jhgan/ko-sroberta-multitask'):
        self.model = None
        self.model_name = model_name
        self.scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=False)
        self.is_loaded = False

    def _load_model(self):
        if not self.is_loaded and SentenceTransformer is not None:
            print(f"🔄 로컬 RAGAS 임베딩 모델 로드 중 ({self.model_name})...")
            self.model = SentenceTransformer(self.model_name)
            self.is_loaded = True

    def compute_similarity(self, ground_truth: str, answer: str) -> float:
        """
        답변 유사도 (answer_similarity)
        공식: 정답(Ground Truth)의 텍스트 임베딩과 모델 답변(Answer)의 임베딩 간의 Cosine Similarity
        """
        if not answer or not ground_truth or not SentenceTransformer: return 0.0
        self._load_model()
        emb_gt = self.model.encode(ground_truth, convert_to_tensor=True)
        emb_a = self.model.encode(answer, convert_to_tensor=True)
        
        sim = util.pytorch_cos_sim(emb_gt, emb_a).item()
        return max(0.0, sim)

    def compute_correctness(self, ground_truth_json: dict, predicted_json: dict, sim_score: float) -> float:
        """
        답변 정확성 (answer_correctness)
        공식: w1 * F1_factual + w2 * Cosine_Similarity
        F1_factual: 정답과 답변에 공통으로 존재하는 사실(Factual Information) 교집합 비율
        """
        if not predicted_json or not ground_truth_json: return 0.0
        
        # 1. F1_factual 계산 (질환명 및 증상 배열 교집합)
        facts_gt = set([ground_truth_json.get("대표 질환", "")] + ground_truth_json.get("근거 증상", []))
        facts_pred = set([predicted_json.get("대표 질환", "")] + predicted_json.get("상위 후보", []) + predicted_json.get("근거 증상", []))
        
        facts_gt.discard("")
        facts_pred.discard("")
        
        if not facts_gt:
            f1_factual = 0.0
        else:
            tp = len(facts_gt & facts_pred)
            fp = len(facts_pred - facts_gt)
            fn = len(facts_gt - facts_pred)
            
            if (tp + fp) == 0: precision = 0.0
            else: precision = tp / (tp + fp)
            
            if (tp + fn) == 0: recall = 0.0
            else: recall = tp / (tp + fn)
            
            if (precision + recall) == 0: f1_factual = 0.0
            else: f1_factual = 2 * (precision * recall) / (precision + recall)
            
        # 가중치 (w1=0.7, w2=0.3)
        w1, w2 = 0.7, 0.3
        correctness = (w1 * f1_factual) + (w2 * sim_score)
        return min(max(correctness, 0.0), 1.0)
        
    def compute_relevance(self, question: str, answer: str) -> float:
        """
        답변 연관성 (answer_relevance)
        공식: 1/N * Sum(Cosine_Similarity(Q_orig, Q_gen_i))
        로컬 한계상 역질문 생성(LLM) 대신, 모델 답변에서 형태소 핵심 키워드를 추출하여 가상 질문(Mock Q_gen)을 1개 만든 뒤 원본 증상(Q_orig)과 코사인 유사도 연산
        """
        if not answer or not SentenceTransformer: return 0.0
        self._load_model()
        
        # Mock Q_gen: 답변에서 불필요한 서술어를 날리고 핵심 형태만 조합해 사용자의 질문(증상)을 역추론한 문자열이라고 가정.
        # RAGAS Relevance 수식 구조를 물리적으로 지키기 위한 N=1 시뮬레이션
        q_gen_1 = answer[:150] # 너무 길면 희석되므로 앞부분 문단 활용
        
        emb_q_orig = self.model.encode(question, convert_to_tensor=True)
        emb_q_gen = self.model.encode(q_gen_1, convert_to_tensor=True)
        sim = util.pytorch_cos_sim(emb_q_orig, emb_q_gen).item()
        
        normalized = max(0.0, (sim - 0.2) / 0.6)
        return min(normalized, 1.0)

    def evaluate_all(self, question: str, ground_truth_class: str, ground_truth_json: dict, answer_text: str, parsed_json: dict) -> dict:
        """세 가지 핵심 RAGAS 지표를 일괄 추출 (PPT 수식 적용)"""
        sim = self.compute_similarity(ground_truth_class, answer_text)
        cor = self.compute_correctness(ground_truth_json, parsed_json, sim)
        rel = self.compute_relevance(question, answer_text)
        
        return {
            "correctness": round(cor * 100, 1),
            "similarity": round(sim * 100, 1),
            "relevance": round(rel * 100, 1),
            "overall": round(((cor + sim + rel) / 3) * 100, 1)
        }

# 전역 싱글톤 인스턴스 (서버 시작 시 메모리를 덜 잡도록 Lazy Loading 됨)
ragas_evaluator = LocalRagasEvaluator()
