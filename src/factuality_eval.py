class FactualityEvaluator:
    def __init__(self):
        self.metric_name = "factuality_proxy_score"
        self.error = ""
        self.summac_model = None
        try:
            from summac.model_summac import SummaCZS

            self.summac_model = SummaCZS(granularity="sentence", model_name="vitc", device="cpu")
            self.metric_name = "SummaCZS"
        except Exception as exc:
            self.error = str(exc)
            self.summac_model = None

    def score(self, source_text: str, summary_text: str, tfidf_cosine: float, entity_hallucination_rate: float) -> float:
        if self.summac_model is not None:
            try:
                result = self.summac_model.score([source_text], [summary_text])
                return float(result["scores"][0])
            except Exception as exc:
                self.error = f"SummaC initialized but failed during scoring: {exc}"
                self.summac_model = None
                self.metric_name = "factuality_proxy_score"
        entity_support_ratio = 1.0 - entity_hallucination_rate
        return float((tfidf_cosine + entity_support_ratio) / 2.0)
