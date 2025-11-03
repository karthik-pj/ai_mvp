from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer
import json
from config import Config

class VectorDB:
    def __init__(self):
        self.client = QdrantClient(
            url=Config.QDRANT_URL,
            api_key=Config.QDRANT_API_KEY,
        )
        self.encoder = SentenceTransformer('all-MiniLM-L6-v2')
        self._ensure_collection()
    
    def _ensure_collection(self):
        try:
            self.client.get_collection(Config.COLLECTION_NAME)
        except Exception:
            self.client.create_collection(
                collection_name=Config.COLLECTION_NAME,
                vectors_config=VectorParams(size=384, distance=Distance.COSINE),
            )
    
    def add_document(self, document_id, text, metadata=None):
        vector = self.encoder.encode(text).tolist()
        
        point = PointStruct(
            id=document_id,
            vector=vector,
            payload={
                "text": text,
                "metadata": metadata or {},
                "document_id": document_id
            }
        )
        
        self.client.upsert(
            collection_name=Config.COLLECTION_NAME,
            wait=True,
            points=[point]
        )
    
    def search(self, query, limit=3):
        query_vector = self.encoder.encode(query).tolist()
        
        results = self.client.search(
            collection_name=Config.COLLECTION_NAME,
            query_vector=query_vector,
            limit=limit
        )
        
        return [
            {
                "text": hit.payload["text"],
                "metadata": hit.payload["metadata"],
                "score": hit.score
            }
            for hit in results
        ]
    
    def add_sample_data(self):
        """Add sample knowledge base data for IT organization"""
        sample_data = [
            {
                "id": 1,
                "text": "Employees are entitled to 12 casual leaves per calendar year. Casual leaves must be applied at least 2 days in advance.",
                "metadata": {"category": "leave_policy", "source": "hr_policy"}
            },
            {
                "id": 2,
                "text": "Sick leave entitlement is 10 days per year with medical certificate required for leaves beyond 3 consecutive days.",
                "metadata": {"category": "leave_policy", "source": "hr_policy"}
            },
            {
                "id": 3,
                "text": "Earned leave accumulation is 1.5 days per month of service, with maximum accumulation of 45 days.",
                "metadata": {"category": "leave_policy", "source": "hr_policy"}
            },
            {
                "id": 4,
                "text": "Maternity leave is 26 weeks for female employees, paternity leave is 15 days for male employees.",
                "metadata": {"category": "leave_policy", "source": "hr_policy"}
            },
            {
                "id": 5,
                "text": "Standard working hours are 9 AM to 6 PM, Monday through Friday with weekends off.",
                "metadata": {"category": "working_hours", "source": "hr_policy"}
            },
            {
                "id": 6,
                "text": "Flexible working hours allow employees to choose start times between 8 AM and 10 AM, completing 9 hours including 1 hour lunch break.",
                "metadata": {"category": "working_hours", "source": "hr_policy"}
            },
            {
                "id": 7,
                "text": "Probation period for new employees is 6 months, during which notice period is 15 days.",
                "metadata": {"category": "employment", "source": "hr_policy"}
            },
            {
                "id": 8,
                "text": "Notice period for confirmed employees is 60 days. Employees can buy out notice period with management approval.",
                "metadata": {"category": "employment", "source": "hr_policy"}
            },
            {
                "id": 9,
                "text": "Salary is paid on the last working day of each month. Components include basic, HRA, special allowance, and performance bonus.",
                "metadata": {"category": "payroll", "source": "finance_policy"}
            },
            {
                "id": 10,
                "text": "Loss of pay deduction is calculated as (Basic + DA) / 30 days for each day of unauthorized absence.",
                "metadata": {"category": "payroll", "source": "finance_policy"}
            },
            {
                "id": 11,
                "text": "Performance bonus is paid quarterly based on individual and company performance metrics.",
                "metadata": {"category": "payroll", "source": "finance_policy"}
            },
            {
                "id": 12,
                "text": "All employees receive comprehensive health insurance covering self, spouse, two children and dependent parents.",
                "metadata": {"category": "benefits", "source": "hr_policy"}
            },
            {
                "id": 13,
                "text": "WFH policy allows up to 2 days per week for eligible roles with manager approval. Stable internet connection is mandatory.",
                "metadata": {"category": "work_policy", "source": "operations"}
            },
            {
                "id": 14,
                "text": "Data security policy requires password changes every 90 days and prohibits sharing login credentials.",
                "metadata": {"category": "it_policy", "source": "security"}
            },
            {
                "id": 15,
                "text": "BYOD policy allows personal devices with mandatory installation of company security software and compliance with data protection guidelines.",
                "metadata": {"category": "it_policy", "source": "security"}
            },
            {
                "id": 16,
                "text": "Expense reimbursement for travel requires submission within 15 days with original bills. Cab reimbursement up to ₹1000 per month for late shifts.",
                "metadata": {"category": "expenses", "source": "finance_policy"}
            },
            {
                "id": 17,
                "text": "Annual performance appraisal cycle runs from April to March with reviews in April and increments effective from June.",
                "metadata": {"category": "performance", "source": "hr_policy"}
            },
            {
                "id": 18,
                "text": "Learning and development budget of ₹25,000 per employee per year for certifications and skill enhancement courses.",
                "metadata": {"category": "training", "source": "hr_policy"}
            },
            {
                "id": 19,
                "text": "Employee referral bonus is ₹50,000 paid after referred candidate completes 3 months of service.",
                "metadata": {"category": "recruitment", "source": "hr_policy"}
            },
            {
                "id": 20,
                "text": "IT support is available 24/7 for critical production issues. For non-critical issues, support hours are 9 AM to 9 PM.",
                "metadata": {"category": "support", "source": "it_policy"}
            },
            {
                "id": 21,
                "text": "Data backup policy requires daily incremental backups and weekly full backups. Critical data must be backed up in real-time.",
                "metadata": {"category": "it_policy", "source": "operations"}
            },
            {
                "id": 22,
                "text": "Code deployment to production requires peer review, QA approval, and change management ticket. Deployments only during maintenance windows.",
                "metadata": {"category": "development", "source": "engineering_policy"}
            },
            {
                "id": 23,
                "text": "Information security training is mandatory for all employees quarterly. Phishing simulation tests are conducted monthly.",
                "metadata": {"category": "security", "source": "compliance"}
            },
            {
                "id": 24,
                "text": "Client data must be encrypted at rest and in transit. Access to production data requires VP level approval.",
                "metadata": {"category": "security", "source": "compliance"}
            },
            {
                "id": 25,
                "text": "Emergency contact information must be updated in HR portal. In case of workplace accident, immediately notify manager and HR.",
                "metadata": {"category": "safety", "source": "hr_policy"}
            },
            {
                "id": 26,
                "text": "Dress code is business casual Monday to Thursday, casual on Fridays. Client meetings require formal business attire.",
                "metadata": {"category": "workplace", "source": "hr_policy"}
            },
            {
                "id": 27,
                "text": "Meeting room bookings can be made through the company portal. Rooms automatically release if unoccupied 15 minutes after booking time.",
                "metadata": {"category": "facilities", "source": "operations"}
            },
            {
                "id": 28,
                "text": "Overtime policy requires prior approval from manager. Compensatory time off provided for weekend work.",
                "metadata": {"category": "working_hours", "source": "hr_policy"}
            },
            {
                "id": 29,
                "text": "Company provides lunch coupons of ₹150 per day for employees working from office. Available through digital wallet app.",
                "metadata": {"category": "benefits", "source": "hr_policy"}
            },
            {
                "id": 30,
                "text": "Exit clearance requires returning all company assets, completing knowledge transfer, and clearance from IT, HR and finance departments.",
                "metadata": {"category": "employment", "source": "hr_policy"}
            }
        ]
        
        for item in sample_data:
            self.add_document(item["id"], item["text"], item["metadata"])