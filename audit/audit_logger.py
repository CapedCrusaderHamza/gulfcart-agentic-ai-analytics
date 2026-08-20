import json
import logging
from typing import Dict, List, Any, Optional
from datetime import datetime
from pathlib import Path
from enum import Enum
import hashlib
import threading


class AuditLevel(Enum):
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"
    SECURITY = "SECURITY"


class AuditEvent:
    def __init__(
        self,
        event_type: str,
        actor: str,
        action: str,
        details: Optional[Dict[str, Any]] = None,
        level: AuditLevel = AuditLevel.INFO,
        timestamp: Optional[str] = None
    ):
        self.event_type = event_type
        self.actor = actor
        self.action = action
        self.details = details or {}
        self.level = level
        self.timestamp = timestamp or datetime.now().isoformat()
        self.event_id = self._generate_event_id()
    
    def _generate_event_id(self) -> str:
        content = f"{self.timestamp}-{self.event_type}-{self.actor}-{self.action}"
        return hashlib.sha256(content.encode()).hexdigest()[:16]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'event_id': self.event_id,
            'event_type': self.event_type,
            'actor': self.actor,
            'action': self.action,
            'details': self.details,
            'level': self.level.value,
            'timestamp': self.timestamp
        }


class AuditLogger:
    def __init__(
        self,
        log_file_path: Optional[str] = None,
        max_file_size_mb: int = 10,
        backup_count: int = 5,
        enable_console_output: bool = True
    ):
        self.log_file_path = log_file_path
        self.max_file_size = max_file_size_mb * 1024 * 1024
        self.backup_count = backup_count
        self.enable_console_output = enable_console_output
        self.events: List[Dict[str, Any]] = []
        self.lock = threading.Lock()
        
        self._setup_logger()
    
    def _setup_logger(self):
        self.logger = logging.getLogger('AuditLogger')
        self.logger.setLevel(logging.DEBUG)
        
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        
        if self.enable_console_output:
            console_handler = logging.StreamHandler()
            console_handler.setLevel(logging.INFO)
            console_handler.setFormatter(formatter)
            self.logger.addHandler(console_handler)
        
        if self.log_file_path:
            file_handler = logging.FileHandler(self.log_file_path)
            file_handler.setLevel(logging.DEBUG)
            file_handler.setFormatter(formatter)
            self.logger.addHandler(file_handler)
    
    def log_event(self, event: AuditEvent) -> str:
        with self.lock:
            event_dict = event.to_dict()
            self.events.append(event_dict)
            
            log_message = (
                f"Event: {event.event_type} | "
                f"Actor: {event.actor} | "
                f"Action: {event.action} | "
                f"Details: {json.dumps(event.details)}"
            )
            
            log_level = getattr(logging, event.level.value, logging.INFO)
            self.logger.log(log_level, log_message)
            
            return event.event_id
    
    def log(
        self,
        event_type: str,
        actor: str,
        action: str,
        details: Optional[Dict[str, Any]] = None,
        level: AuditLevel = AuditLevel.INFO
    ) -> str:
        event = AuditEvent(
            event_type=event_type,
            actor=actor,
            action=action,
            details=details,
            level=level
        )
        return self.log_event(event)
    
    def log_data_access(
        self,
        actor: str,
        table_name: str,
        access_type: str,
        record_count: int,
        filters: Optional[Dict[str, Any]] = None
    ) -> str:
        return self.log(
            event_type="data_access",
            actor=actor,
            action=f"{access_type}_access",
            details={
                'table_name': table_name,
                'record_count': record_count,
                'filters': filters or {}
            },
            level=AuditLevel.INFO
        )
    
    def log_data_modification(
        self,
        actor: str,
        table_name: str,
        operation: str,
        affected_records: int,
        changes: Optional[Dict[str, Any]] = None
    ) -> str:
        return self.log(
            event_type="data_modification",
            actor=actor,
            action=operation,
            details={
                'table_name': table_name,
                'affected_records': affected_records,
                'changes': changes or {}
            },
            level=AuditLevel.WARNING
        )
    
    def log_security_event(
        self,
        actor: str,
        event_type: str,
        details: Optional[Dict[str, Any]] = None
    ) -> str:
        return self.log(
            event_type="security",
            actor=actor,
            action=event_type,
            details=details or {},
            level=AuditLevel.SECURITY
        )
    
    def log_system_event(
        self,
        component: str,
        event_type: str,
        details: Optional[Dict[str, Any]] = None
    ) -> str:
        return self.log(
            event_type="system",
            actor=component,
            action=event_type,
            details=details or {},
            level=AuditLevel.INFO
        )
    
    def get_events(
        self,
        limit: int = 100,
        event_type: Optional[str] = None,
        actor: Optional[str] = None,
        level: Optional[AuditLevel] = None,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        with self.lock:
            filtered_events = self.events.copy()
            
            if event_type:
                filtered_events = [e for e in filtered_events if e['event_type'] == event_type]
            
            if actor:
                filtered_events = [e for e in filtered_events if e['actor'] == actor]
            
            if level:
                filtered_events = [e for e in filtered_events if e['level'] == level.value]
            
            if start_time:
                filtered_events = [e for e in filtered_events if e['timestamp'] >= start_time]
            
            if end_time:
                filtered_events = [e for e in filtered_events if e['timestamp'] <= end_time]
            
            return filtered_events[-limit:]
    
    def get_event_by_id(self, event_id: str) -> Optional[Dict[str, Any]]:
        with self.lock:
            for event in self.events:
                if event['event_id'] == event_id:
                    return event.copy()
            return None
    
    def get_statistics(self) -> Dict[str, Any]:
        with self.lock:
            if not self.events:
                return {'total_events': 0}
            
            total_events = len(self.events)
            event_types = {}
            actors = {}
            levels = {}
            
            for event in self.events:
                event_types[event['event_type']] = event_types.get(event['event_type'], 0) + 1
                actors[event['actor']] = actors.get(event['actor'], 0) + 1
                levels[event['level']] = levels.get(event['level'], 0) + 1
            
            return {
                'total_events': total_events,
                'event_types': event_types,
                'top_actors': dict(sorted(actors.items(), key=lambda x: x[1], reverse=True)[:5]),
                'level_distribution': levels,
                'first_event': self.events[0]['timestamp'] if self.events else None,
                'last_event': self.events[-1]['timestamp'] if self.events else None
            }
    
    def export_events(
        self,
        output_path: str,
        format: str = 'json',
        filters: Optional[Dict[str, Any]] = None
    ) -> None:
        events_to_export = self.events
        
        if filters:
            if 'event_type' in filters:
                events_to_export = [e for e in events_to_export if e['event_type'] == filters['event_type']]
            if 'actor' in filters:
                events_to_export = [e for e in events_to_export if e['actor'] == filters['actor']]
            if 'level' in filters:
                events_to_export = [e for e in events_to_export if e['level'] == filters['level']]
        
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        if format == 'json':
            with open(output_file, 'w') as f:
                json.dump(events_to_export, f, indent=2)
        elif format == 'csv':
            import pandas as pd
            df = pd.DataFrame(events_to_export)
            df.to_csv(output_file, index=False)
        else:
            raise ValueError(f"Unsupported format: {format}")
    
    def clear_events(self, before_timestamp: Optional[str] = None) -> int:
        with self.lock:
            if before_timestamp:
                original_count = len(self.events)
                self.events = [e for e in self.events if e['timestamp'] >= before_timestamp]
                return original_count - len(self.events)
            else:
                count = len(self.events)
                self.events.clear()
                return count
    
    def rotate_log_file(self) -> bool:
        if not self.log_file_path:
            return False
        
        try:
            log_path = Path(self.log_file_path)
            if log_path.exists() and log_path.stat().st_size > self.max_file_size:
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                backup_path = log_path.parent / f"{log_path.stem}_{timestamp}{log_path.suffix}"
                log_path.rename(backup_path)
                
                # Remove old backups if exceeding backup_count
                backups = sorted(log_path.parent.glob(f"{log_path.stem}_*{log_path.suffix}"))
                while len(backups) > self.backup_count:
                    backups[0].unlink()
                    backups.pop(0)
                
                # Re-setup logger with new file
                for handler in self.logger.handlers[:]:
                    if isinstance(handler, logging.FileHandler):
                        self.logger.removeHandler(handler)
                
                file_handler = logging.FileHandler(self.log_file_path)
                file_handler.setLevel(logging.DEBUG)
                formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
                file_handler.setFormatter(formatter)
                self.logger.addHandler(file_handler)
                
                return True
        except Exception:
            return False
        
        return False


def main():
    # Initialize audit logger
    output_dir = Path(__file__).parent.parent / 'outputs'
    output_dir.mkdir(exist_ok=True)
    
    log_file = output_dir / 'audit.log'
    logger = AuditLogger(
        log_file_path=str(log_file),
        enable_console_output=True
    )
    
    print("=== AUDIT LOGGER DEMONSTRATION ===\n")
    
    # Log various types of events
    event1_id = logger.log_data_access(
        actor="user_123",
        table_name="transactions",
        access_type="read",
        record_count=50,
        filters={"date_range": "2024-01-01 to 2024-01-31"}
    )
    print(f"Logged data access event: {event1_id}")
    
    event2_id = logger.log_data_modification(
        actor="admin",
        table_name="users",
        operation="update",
        affected_records=1,
        changes={"field": "email", "old": "old@email.com", "new": "new@email.com"}
    )
    print(f"Logged data modification event: {event2_id}")
    
    event3_id = logger.log_security_event(
        actor="security_system",
        event_type="failed_login_attempt",
        details={"ip_address": "192.168.1.100", "username": "admin"}
    )
    print(f"Logged security event: {event3_id}")
    
    event4_id = logger.log_system_event(
        component="variance_engine",
        event_type="analysis_completed",
        details={"rows_processed": 1000, "duration_seconds": 2.5}
    )
    print(f"Logged system event: {event4_id}")
    
    # Get statistics
    print("\n=== AUDIT STATISTICS ===")
    stats = logger.get_statistics()
    print(f"Total events: {stats['total_events']}")
    print(f"Event types: {stats['event_types']}")
    print(f"Top actors: {stats['top_actors']}")
    print(f"Level distribution: {stats['level_distribution']}")
    
    # Get filtered events
    print("\n=== FILTERED EVENTS ===")
    security_events = logger.get_events(event_type="security", limit=10)
    print(f"Security events: {len(security_events)}")
    
    # Export events
    export_path = output_dir / 'audit_export.json'
    logger.export_events(str(export_path), format='json')
    print(f"\nExported events to: {export_path}")
    
    # Get specific event
    print("\n=== SPECIFIC EVENT RETRIEVAL ===")
    event = logger.get_event_by_id(event1_id)
    if event:
        print(f"Event {event1_id}: {event['event_type']} by {event['actor']}")


if __name__ == '__main__':
    main()
