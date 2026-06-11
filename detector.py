import re, torch, numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sentence_transformers import SentenceTransformer, util

class FinancialHallucinationDetector:
    def __init__(self):
        print("Loading NLI model...")
        self.nli_tokenizer = AutoTokenizer.from_pretrained("cross-encoder/nli-deberta-v3-small")
        self.nli_model = AutoModelForSequenceClassification.from_pretrained("cross-encoder/nli-deberta-v3-small")
        self.nli_model.eval()
        print("Loading similarity model...")
        self.sim_model = SentenceTransformer("all-MiniLM-L6-v2")
        try:
            import spacy
            self.nlp = spacy.load("en_core_web_sm")
        except:
            self.nlp = None

    def split_into_claims(self, text):
        if self.nlp:
            doc = self.nlp(text)
            return [s.text.strip() for s in doc.sents if len(s.text.strip()) > 15]
        return [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if len(s.strip()) > 15]

    def check_nli(self, context, claim):
        inputs = self.nli_tokenizer(context[:1500], claim, return_tensors="pt", truncation=True, max_length=512, padding=True)
        with torch.no_grad():
            probs = torch.softmax(self.nli_model(**inputs).logits, dim=-1).squeeze()
        return {"contradiction": probs[0].item(), "entailment": probs[1].item(), "neutral": probs[2].item()}

    def numerical_score(self, claim, context):
        pattern = r'\$?[\d,]+(?:\.\d+)?\s*(?:million|billion|trillion|%|percent)?'
        nums = re.findall(pattern, claim.lower())
        if not nums:
            return 1.0
        ctx_nums = re.findall(pattern, context.lower())
        return sum(1 for n in nums if n in ctx_nums) / len(nums)

    def semantic_similarity(self, claim, context):
        emb = self.sim_model.encode([claim, context[:1500]], convert_to_tensor=True)
        return util.cos_sim(emb[0], emb[1]).item()

    def classify_claim(self, nli, num_score, sim_score):
        h_score = 0.4 * nli["contradiction"] + 0.4 * (1 - num_score) + 0.2 * max(0, 0.35 - sim_score)
        # Flag as hallucinated if numbers are wrong OR NLI contradicts
        if nli["contradiction"] > 0.4 or h_score > 0.30 or num_score < 0.5:
            return "HALLUCINATED", round(max(nli["contradiction"], h_score), 3), round(h_score, 3)
        elif nli["entailment"] > 0.4 and num_score >= 0.7:
            return "SUPPORTED", round(nli["entailment"], 3), round(h_score, 3)
        return "UNVERIFIABLE", round(nli["neutral"], 3), round(h_score, 3)

    def analyze(self, generated_text, source_context):
        results = []
        for claim in self.split_into_claims(generated_text):
            nli = self.check_nli(source_context, claim)
            num = self.numerical_score(claim, source_context)
            sim = self.semantic_similarity(claim, source_context)
            label, conf, h = self.classify_claim(nli, num, sim)
            results.append({"claim": claim, "label": label, "confidence": conf,
                            "hallucination_score": h, "entailment": round(nli["entailment"],3),
                            "contradiction": round(nli["contradiction"],3), "numerical": round(num,3), "similarity": round(sim,3)})
        return results

    def aggregate_scores(self, results):
        if not results: return {}
        labels = [r["label"] for r in results]
        scores = [r["hallucination_score"] for r in results]
        return {"overall_hallucination_score": round(float(np.mean(scores)),3),
                "n_claims": len(results),
                "n_hallucinated": sum(1 for l in labels if l == "HALLUCINATED"),
                "n_supported": sum(1 for l in labels if l == "SUPPORTED"),
                "hallucination_rate": round(sum(1 for l in labels if l == "HALLUCINATED")/len(labels),3)}

if __name__ == "__main__":
    d = FinancialHallucinationDetector()
    SOURCE = "Apple reported net sales of $394.3 billion for FY2022, up 7.8%. iPhone revenue was $205.5 billion. Net income was $99.8 billion and EPS was $6.11."
    GENERATED = "Apple revenues hit $400 billion, up 15%. iPhone generated $250 billion. Net income was $99.8 billion with EPS of $6.11."
    results = d.analyze(GENERATED, SOURCE)
    for r in results:
        print(f"{r['label']:15} [{r['hallucination_score']:.2f}]  {r['claim'][:80]}")
    print("\nMetrics:", d.aggregate_scores(results))
