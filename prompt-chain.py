
import os
import requests
from openai import OpenAI
from dotenv import load_dotenv
from typing import List

# Load environment variables
load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

MODEL_NAME = "openai/gpt-3.5-turbo"  
BASE_URL = "https://openrouter.ai/api/v1"

# --- Prompt Chain Implementation Class ---

class CustomerSupportChain:
    """
    Implements a 5-step prompt chain for classifying and responding to 
    customer bank queries using the OpenRouter/OpenAI API.
    """
    
    def __init__(self, api_key: str, model_name: str, base_url: str):
        """Initializes the API client."""
        # The openai client can be configured to use any base_url compatible with the OpenAI API spec
        self.client = OpenAI(
            api_key=api_key, 
            base_url=base_url
        )
        self.model = model_name
        self.categories = (
            "Account Opening, Billing Issue, Account Access, Transaction Inquiry, "
            "Card Services, Account Statement, Loan Inquiry, General Information"
        )
        self.system_prompt = (
            "You are a hyper-efficient, highly specialized AI component of a bank's customer support system. "
            "Your sole function is to execute the specific, constrained instructions provided in each prompt stage. "
            "You must adhere strictly to the requested output format (e.g., 'only a comma-separated list', 'Output only the name')."
        )

    def _call_llm(self, user_prompt: str) -> str:
        """Helper function to call the LLM API."""
        try:
            # Note: OpenRouter requires the model name to be prefixed, e.g., 'openai/gpt-4o'
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.0  # Set to 0.0 for deterministic, accurate classification
            )
            # Clean up the output by stripping leading/trailing whitespace
            return response.choices[0].message.content.strip()
        except Exception as e:
            return f"API Error in LLM Call: {e}"

    def run_prompt_chain(self, customer_query: str) -> List[str]:
        """
        Executes the 5-stage prompt chain sequentially.

        Args:
            customer_query: The free-text query from the customer.

        Returns:
            A list of intermediate outputs from each of the five stages.
        """
        intermediate_outputs = []

        # --- STAGE 1: Interpret the Customer's Intent ---
        prompt_1 = (
            f"Analyze the customer query below. Your goal is to deeply understand the user's need. "
            f"Summarize the core intent, the specific product or service they are asking about, "
            f"and the main action they want to take. Respond with only a concise, analytical summary of the customer's intent.\n\n"
            f"Customer Query: \"{customer_query}\""
        )
        intent_summary = self._call_llm(prompt_1)
        intermediate_outputs.append(intent_summary)
        if "API Error" in intent_summary: return intermediate_outputs

        # --- STAGE 2: Map the Query to Possible Categories ---
        prompt_2 = (
            f"Based on the interpreted intent from the previous step, select the 2-3 most plausible categories from the following list. "
            f"Consider categories that are closely related or could be interpreted in different ways.\n\n"
            f"Available Categories: [{self.categories}]\n\n"
            f"Previous Step's Intent Summary: \"{intent_summary}\"\n\n"
            f"Output only a comma-separated list of the 2 or 3 most plausible categories."
        )
        plausible_categories = self._call_llm(prompt_2)
        intermediate_outputs.append(plausible_categories)
        if "API Error" in plausible_categories: return intermediate_outputs

        # --- STAGE 3: Choose the Most Appropriate Category ---
        prompt_3 = (
            f"From the list of plausible categories provided in the previous step, select the SINGLE best and most appropriate category "
            f"that precisely matches the customer's intent.\n\n"
            f"Plausible Categories: \"{plausible_categories}\"\n"
            f"Previous Step's Intent Summary: \"{intent_summary}\"\n\n"
            f"Output only the name of the chosen category."
        )
        final_category = self._call_llm(prompt_3)
        intermediate_outputs.append(final_category)
        if "API Error" in final_category: return intermediate_outputs

        # --- STAGE 4: Extract Additional Details ---
        prompt_4 = (
            f"The confirmed category is: \"{final_category}\".\n"
            f"The customer's core need is: \"{intent_summary}\".\n\n"
            f"Based on this category and intent, what critical pieces of information are MISSING from the original query that a human agent would need to resolve the issue? "
            f"Do not ask about common identifiers like 'account number' or 'name'—focus on specific request details.\n\n"
            f"Examples of critical missing details could include: 'Transaction date and amount' for a Transaction Inquiry, "
            f"'Device/Browser being used' for Account Access, or 'Type of statement (monthly/annual)' for Account Statement.\n\n"
            f"If no specific details are needed (e.g., for General Information), state 'No further details required for initial response.'\n\n"
            f"Output a single, concise sentence that identifies the missing details."
        )
        missing_details = self._call_llm(prompt_4)
        intermediate_outputs.append(missing_details)
        if "API Error" in missing_details: return intermediate_outputs

        # --- STAGE 5: Generate a Short Response ---
        prompt_5 = (
            f"You are an intelligent customer support system. Based on the customer's final category and the identified need for additional details, "
            f"generate a brief, professional, and empathetic response.\n\n"
            f"The response should:\n"
            f"1. Acknowledge the issue/request using the confirmed category.\n"
            f"2. Clearly and politely request the specific missing information identified in the previous step.\n"
            f"3. Be under 50 words.\n\n"
            f"Confirmed Category: \"{final_category}\"\n"
            f"Missing Details: \"{missing_details}\"\n\n"
            f"Customer Query: \"{customer_query}\""
        )
        final_response = self._call_llm(prompt_5)
        intermediate_outputs.append(final_response)

        return intermediate_outputs

# --- Example Usage ---
if __name__ == "__main__":
    
    # Instantiate the chain
    chain_processor = CustomerSupportChain(
        api_key=OPENROUTER_API_KEY, 
        model_name=MODEL_NAME, 
        base_url=BASE_URL
    )

    print(f"--- Initializing Prompt Chain with Model: {MODEL_NAME} ---")
    
    # Example Query 1: Account Access
    # Accept user input directly from terminal
    customer_query = input("Enter your customer query: ")

    results = chain_processor.run_prompt_chain(customer_query)

    print("\n--- Final Intermediate Outputs ---")
    print("Stage 1 (Intent Summary):", results[0])
    print("Stage 2 (Plausible Categories):", results[1])
    print("Stage 3 (Final Category):", results[2])
    print("Stage 4 (Missing Details):", results[3])
    print("Stage 5 (Final Response):", results[4])

    