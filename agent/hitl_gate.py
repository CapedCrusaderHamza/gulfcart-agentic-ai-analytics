import json
from typing import Dict, List, Any, Optional, Callable
from datetime import datetime
from enum import Enum
from pathlib import Path
import threading
import time


class ApprovalStatus(Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    EXPIRED = "expired"


class HITLGate:
    def __init__(self, timeout_seconds: int = 300, max_retries: int = 3):
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.pending_requests: Dict[str, Dict[str, Any]] = {}
        self.approval_history: List[Dict[str, Any]] = []
        self.lock = threading.Lock()
        
    def create_request(
        self,
        action_type: str,
        action_data: Dict[str, Any],
        requestor: str = "system",
        priority: str = "normal",
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        request_id = f"REQ-{datetime.now().strftime('%Y%m%d%H%M%S')}-{len(self.pending_requests)}"
        
        request = {
            'request_id': request_id,
            'action_type': action_type,
            'action_data': action_data,
            'requestor': requestor,
            'priority': priority,
            'metadata': metadata or {},
            'status': ApprovalStatus.PENDING.value,
            'created_at': datetime.now().isoformat(),
            'expires_at': (datetime.now().timestamp() + self.timeout_seconds),
            'retry_count': 0,
            'approver': None,
            'approval_notes': None
        }
        
        with self.lock:
            self.pending_requests[request_id] = request
        
        return request_id
    
    def get_request(self, request_id: str) -> Optional[Dict[str, Any]]:
        with self.lock:
            return self.pending_requests.get(request_id)
    
    def approve_request(
        self,
        request_id: str,
        approver: str,
        notes: Optional[str] = None
    ) -> bool:
        with self.lock:
            request = self.pending_requests.get(request_id)
            
            if not request:
                return False
            
            if request['status'] != ApprovalStatus.PENDING.value:
                return False
            
            if datetime.now().timestamp() > request['expires_at']:
                request['status'] = ApprovalStatus.EXPIRED.value
                self._archive_request(request)
                return False
            
            request['status'] = ApprovalStatus.APPROVED.value
            request['approver'] = approver
            request['approval_notes'] = notes
            request['approved_at'] = datetime.now().isoformat()
            
            self._archive_request(request)
            del self.pending_requests[request_id]
            
            return True
    
    def reject_request(
        self,
        request_id: str,
        approver: str,
        reason: Optional[str] = None
    ) -> bool:
        with self.lock:
            request = self.pending_requests.get(request_id)
            
            if not request:
                return False
            
            if request['status'] != ApprovalStatus.PENDING.value:
                return False
            
            request['status'] = ApprovalStatus.REJECTED.value
            request['approver'] = approver
            request['approval_notes'] = reason
            request['rejected_at'] = datetime.now().isoformat()
            
            self._archive_request(request)
            del self.pending_requests[request_id]
            
            return True
    
    def retry_request(self, request_id: str) -> bool:
        with self.lock:
            request = self.pending_requests.get(request_id)
            
            if not request:
                return False
            
            if request['retry_count'] >= self.max_retries:
                return False
            
            request['retry_count'] += 1
            request['created_at'] = datetime.now().isoformat()
            request['expires_at'] = (datetime.now().timestamp() + self.timeout_seconds)
            
            return True
    
    def _archive_request(self, request: Dict[str, Any]) -> None:
        self.approval_history.append(request.copy())
    
    def get_pending_requests(self) -> List[Dict[str, Any]]:
        with self.lock:
            return [req.copy() for req in self.pending_requests.values()]
    
    def get_approval_history(
        self,
        limit: int = 100,
        status_filter: Optional[ApprovalStatus] = None
    ) -> List[Dict[str, Any]]:
        with self.lock:
            history = self.approval_history.copy()
            
            if status_filter:
                history = [req for req in history if req['status'] == status_filter.value]
            
            return history[-limit:]
    
    def cleanup_expired_requests(self) -> int:
        expired_count = 0
        current_time = datetime.now().timestamp()
        
        with self.lock:
            expired_ids = [
                req_id for req_id, req in self.pending_requests.items()
                if current_time > req['expires_at']
            ]
            
            for req_id in expired_ids:
                request = self.pending_requests[req_id]
                request['status'] = ApprovalStatus.EXPIRED.value
                self._archive_request(request)
                del self.pending_requests[req_id]
                expired_count += 1
        
        return expired_count
    
    def await_approval(
        self,
        request_id: str,
        callback: Optional[Callable[[bool, Dict[str, Any]], None]] = None,
        check_interval: float = 1.0
    ) -> Dict[str, Any]:
        start_time = time.time()
        
        while True:
            request = self.get_request(request_id)
            
            if not request:
                return {
                    'success': False,
                    'message': 'Request not found',
                    'request_id': request_id
                }
            
            if request['status'] != ApprovalStatus.PENDING.value:
                result = {
                    'success': request['status'] == ApprovalStatus.APPROVED.value,
                    'status': request['status'],
                    'request_id': request_id,
                    'approver': request.get('approver'),
                    'notes': request.get('approval_notes')
                }
                
                if callback:
                    callback(result['success'], request)
                
                return result
            
            if time.time() - start_time > self.timeout_seconds:
                self.cleanup_expired_requests()
                return {
                    'success': False,
                    'message': 'Request timed out',
                    'request_id': request_id
                }
            
            time.sleep(check_interval)
    
    def save_state(self, file_path: str) -> None:
        state = {
            'pending_requests': self.pending_requests,
            'approval_history': self.approval_history,
            'saved_at': datetime.now().isoformat()
        }
        
        with open(file_path, 'w') as f:
            json.dump(state, f, indent=2, default=str)
    
    def load_state(self, file_path: str) -> bool:
        try:
            with open(file_path, 'r') as f:
                state = json.load(f)
            
            with self.lock:
                self.pending_requests = state.get('pending_requests', {})
                self.approval_history = state.get('approval_history', [])
            
            return True
        except (FileNotFoundError, json.JSONDecodeError):
            return False


class AutoApprovalPolicy:
    def __init__(self, hitl_gate: HITLGate):
        self.hitl_gate = hitl_gate
        self.auto_approve_rules: List[Callable[[Dict[str, Any]], bool]] = []
    
    def add_rule(self, rule: Callable[[Dict[str, Any]], bool]) -> None:
        self.auto_approve_rules.append(rule)
    
    def should_auto_approve(self, request: Dict[str, Any]) -> bool:
        return all(rule(request) for rule in self.auto_approve_rules)
    
    def process_with_auto_approval(
        self,
        action_type: str,
        action_data: Dict[str, Any],
        requestor: str = "system"
    ) -> Dict[str, Any]:
        request_id = self.hitl_gate.create_request(
            action_type=action_type,
            action_data=action_data,
            requestor=requestor
        )
        
        request = self.hitl_gate.get_request(request_id)
        
        if self.should_auto_approve(request):
            self.hitl_gate.approve_request(
                request_id=request_id,
                approver="auto_approval_system",
                notes="Auto-approved based on policy rules"
            )
            return {
                'success': True,
                'auto_approved': True,
                'request_id': request_id
            }
        
        return {
            'success': False,
            'auto_approved': False,
            'request_id': request_id,
            'message': 'Manual approval required'
        }


def main():
    gate = HITLGate(timeout_seconds=60, max_retries=2)
    
    print("=== HITL GATE DEMONSTRATION ===\n")
    
    # Create some test requests
    request1 = gate.create_request(
        action_type="data_deletion",
        action_data={"table": "users", "record_count": 100},
        requestor="admin_script",
        priority="high"
    )
    
    request2 = gate.create_request(
        action_type="schema_change",
        action_data={"table": "transactions", "change": "add_column"},
        requestor="migration_tool",
        priority="normal"
    )
    
    print(f"Created requests: {request1}, {request2}")
    
    # List pending requests
    pending = gate.get_pending_requests()
    print(f"\nPending requests: {len(pending)}")
    for req in pending:
        print(f"  - {req['request_id']}: {req['action_type']} ({req['priority']})")
    
    # Approve first request
    approved = gate.approve_request(
        request_id=request1,
        approver="admin",
        notes="Approved as per data retention policy"
    )
    print(f"\nRequest {request1} approved: {approved}")
    
    # Reject second request
    rejected = gate.reject_request(
        request_id=request2,
        approver="dba",
        reason="Schema changes require DBA review during business hours"
    )
    print(f"Request {request2} rejected: {rejected}")
    
    # Check pending again
    pending = gate.get_pending_requests()
    print(f"\nPending requests after actions: {len(pending)}")
    
    # View approval history
    history = gate.get_approval_history(limit=10)
    print(f"\nApproval history: {len(history)} entries")
    for entry in history:
        print(f"  - {entry['request_id']}: {entry['status']} by {entry.get('approver', 'N/A')}")
    
    # Test auto-approval policy
    print("\n=== AUTO APPROVAL POLICY ===")
    policy = AutoApprovalPolicy(gate)
    
    # Add a rule that auto-approves read-only operations
    def read_only_rule(request: Dict[str, Any]) -> bool:
        return request['action_type'] in ['data_query', 'report_generation', 'analytics']
    
    policy.add_rule(read_only_rule)
    
    # Test auto-approval
    result = policy.process_with_auto_approval(
        action_type="data_query",
        action_data={"query": "SELECT * FROM users LIMIT 10"},
        requestor="analytics_bot"
    )
    print(f"Auto-approval result: {result}")
    
    # Test manual approval required
    result = policy.process_with_auto_approval(
        action_type="data_deletion",
        action_data={"table": "logs", "record_count": 50},
        requestor="cleanup_script"
    )
    print(f"Manual approval result: {result}")
    
    # Save state
    output_path = Path(__file__).parent.parent / 'outputs' / 'hitl_gate_state.json'
    gate.save_state(str(output_path))
    print(f"\nGate state saved to: {output_path}")


if __name__ == '__main__':
    main()
