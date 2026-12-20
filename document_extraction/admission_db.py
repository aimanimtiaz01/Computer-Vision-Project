"""Additive AMIS document tables and admission-related database access.
Uses existing database.get_connection() without altering the four CBT tables.
"""
import json
from pathlib import Path
from database import get_connection
from eligibility_assessment import assessment, percentage

DDL = [
"""CREATE TABLE IF NOT EXISTS applicants (
 applicant_id VARCHAR(100) PRIMARY KEY,
 full_name VARCHAR(200) NOT NULL,
 registration_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
 application_status VARCHAR(80) NOT NULL DEFAULT 'Documents Pending'
) ENGINE=InnoDB""",
"""CREATE TABLE IF NOT EXISTS academic_documents (
 document_id BIGINT AUTO_INCREMENT PRIMARY KEY,
 applicant_id VARCHAR(100) NOT NULL,
 document_type ENUM('matric','intermediate_complete','first_year') NOT NULL,
 file_path VARCHAR(500) NOT NULL,
 upload_datetime TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
 extraction_status VARCHAR(50) NOT NULL DEFAULT 'Pending',
 document_quality_status VARCHAR(80) DEFAULT NULL,
 is_current BOOLEAN NOT NULL DEFAULT TRUE,
 CONSTRAINT fk_docs_applicant FOREIGN KEY (applicant_id)
  REFERENCES applicants(applicant_id),
 INDEX ix_docs_applicant_type (applicant_id,document_type,is_current)
) ENGINE=InnoDB""",
"""CREATE TABLE IF NOT EXISTS extracted_academic_records (
 record_id BIGINT AUTO_INCREMENT PRIMARY KEY,
 applicant_id VARCHAR(100) NOT NULL,
 document_id BIGINT NOT NULL UNIQUE,
 examination_type VARCHAR(50) NOT NULL,
 examination_year VARCHAR(20),
 board_name VARCHAR(150),
 roll_number VARCHAR(100),
 registration_number VARCHAR(100),
 student_name VARCHAR(200),
 father_name VARCHAR(200),
 obtained_marks DECIMAL(10,2),
 total_marks DECIMAL(10,2),
 percentage DECIMAL(6,2),
 result_status VARCHAR(100),
 ocr_confidence FLOAT,
 raw_extraction JSON NOT NULL,
 confirmed_extraction JSON DEFAULT NULL,
 review_status VARCHAR(30) NOT NULL DEFAULT 'Needs Review',
 confirmed_at DATETIME DEFAULT NULL,
 CONSTRAINT fk_records_doc FOREIGN KEY (document_id)
  REFERENCES academic_documents(document_id),
 INDEX ix_records_applicant (applicant_id)
) ENGINE=InnoDB""",
"""CREATE TABLE IF NOT EXISTS academic_record_corrections (
 correction_id BIGINT AUTO_INCREMENT PRIMARY KEY,
 record_id BIGINT NOT NULL,
 old_values JSON NOT NULL,
 new_values JSON NOT NULL,
 changed_by VARCHAR(120) NOT NULL,
 corrected_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
 CONSTRAINT fk_correction_record FOREIGN KEY (record_id)
  REFERENCES extracted_academic_records(record_id)
) ENGINE=InnoDB""",
"""CREATE TABLE IF NOT EXISTS eligibility_assessments (
 assessment_id BIGINT AUTO_INCREMENT PRIMARY KEY,
 applicant_id VARCHAR(100) NOT NULL,
 matric_percentage DECIMAL(6,2),
 intermediate_percentage DECIMAL(6,2),
 first_year_percentage DECIMAL(6,2),
 result_awaiting_status BOOLEAN NOT NULL DEFAULT FALSE,
 academic_eligibility_status VARCHAR(120) NOT NULL,
 cbt_eligibility_status VARCHAR(30) NOT NULL,
 cbt_result VARCHAR(50) NOT NULL DEFAULT 'Not Taken',
 final_admission_decision VARCHAR(50) NOT NULL DEFAULT 'Pending',
 assessment_datetime TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
 assessment_remarks TEXT,
 CONSTRAINT fk_assess_applicant FOREIGN KEY (applicant_id)
  REFERENCES applicants(applicant_id),
 INDEX ix_assess_latest (applicant_id,assessment_id)
) ENGINE=InnoDB"""
]


def initialize_tables():
    cn = get_connection()
    if cn is None: raise RuntimeError('MySQL connection failed')
    try:
        with cn.cursor() as cur:
            for sql in DDL: cur.execute(sql)
        cn.commit()
    finally: cn.close()


def register_applicant(applicant_id, full_name):
    applicant_id, full_name = applicant_id.strip(), full_name.strip()
    if not applicant_id or not full_name: raise ValueError('Applicant ID and name required.')
    cn = get_connection()
    if cn is None: raise RuntimeError('MySQL connection failed')
    try:
        with cn.cursor() as cur:
            cur.execute('SELECT full_name FROM applicants WHERE applicant_id=%s', (applicant_id,))
            current = cur.fetchone()
            if current and current[0] != full_name:
                raise ValueError('Applicant ID already registered with a different name.')
            if not current:
                cur.execute('INSERT INTO applicants(applicant_id,full_name) VALUES (%s,%s)',(applicant_id,full_name))
        cn.commit()
    finally: cn.close()


def save_uploaded_document(applicant_id, kind, file_path, extracted):
    cn = get_connection()
    if cn is None: raise RuntimeError('MySQL connection failed')
    try:
        with cn.cursor() as cur:
            cur.execute('UPDATE academic_documents SET is_current=FALSE WHERE applicant_id=%s AND document_type=%s', (applicant_id,kind))
            cur.execute('''INSERT INTO academic_documents(applicant_id,document_type,file_path,extraction_status,document_quality_status)
               VALUES (%s,%s,%s,%s,%s)''',(applicant_id,kind,file_path,'Needs Review',extracted['quality_status']))
            document_id = cur.lastrowid
            cur.execute('''INSERT INTO extracted_academic_records
              (applicant_id,document_id,examination_type,examination_year,board_name,roll_number,
               registration_number,student_name,father_name,obtained_marks,total_marks,result_status,
               ocr_confidence,raw_extraction)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)''',(
               applicant_id,document_id,kind,extracted.get('examination_year'),extracted.get('board_name'),
               extracted.get('roll_number'),extracted.get('registration_number'),extracted.get('student_name'),
               extracted.get('father_name'),extracted.get('obtained_marks'),extracted.get('total_marks'),
               extracted.get('result_status'),extracted.get('ocr_confidence'),json.dumps(extracted)))
        cn.commit()
        return document_id
    except Exception:
        cn.rollback()
        raise
    finally: cn.close()


def get_current_records(applicant_id):
    cn = get_connection()
    if cn is None: raise RuntimeError('MySQL connection failed')
    try:
        with cn.cursor(dictionary=True) as cur:
            cur.execute('''SELECT d.document_id,d.document_type,d.file_path,d.document_quality_status,
                 r.record_id,r.raw_extraction,r.confirmed_extraction,r.review_status
                 FROM academic_documents d JOIN extracted_academic_records r ON r.document_id=d.document_id
                 WHERE d.applicant_id=%s AND d.is_current=TRUE
                 ORDER BY d.document_id DESC''',(applicant_id,))
            rows = cur.fetchall()
        for r in rows:
            for field in ('raw_extraction','confirmed_extraction'):
                if isinstance(r[field],str): r[field] = json.loads(r[field])
        return rows
    finally: cn.close()


def confirm_record(applicant_id, record_id, corrected, changed_by):
    # The user must review rather than implicitly trusting OCR.
    obtained = float(corrected['obtained_marks'])
    total = float(corrected['total_marks'])
    corrected['percentage'] = percentage(obtained,total)
    cn = get_connection()
    if cn is None: raise RuntimeError('MySQL connection failed')
    try:
        with cn.cursor(dictionary=True) as cur:
            cur.execute('''SELECT r.confirmed_extraction,r.raw_extraction FROM extracted_academic_records r
                JOIN academic_documents d ON d.document_id=r.document_id
                WHERE r.record_id=%s AND d.applicant_id=%s AND d.is_current=TRUE FOR UPDATE''',
                (record_id,applicant_id))
            old = cur.fetchone()
            if not old: raise ValueError('Current record not found for applicant.')
            prior = old['confirmed_extraction'] or old['raw_extraction']
            if isinstance(prior,str): prior=json.loads(prior)
            cur.execute('''UPDATE extracted_academic_records SET student_name=%s,father_name=%s,
                roll_number=%s,registration_number=%s,board_name=%s,examination_year=%s,
                obtained_marks=%s,total_marks=%s,percentage=%s,result_status=%s,
                confirmed_extraction=%s,review_status='Confirmed',confirmed_at=NOW()
                WHERE record_id=%s''',(
                corrected.get('student_name'),corrected.get('father_name'),corrected.get('roll_number'),
                corrected.get('registration_number'),corrected.get('board_name'),corrected.get('examination_year'),
                obtained,total,corrected['percentage'],corrected.get('result_status'),json.dumps(corrected),record_id))
            cur.execute('''INSERT INTO academic_record_corrections(record_id,old_values,new_values,changed_by)
                VALUES (%s,%s,%s,%s)''',(record_id,json.dumps(prior),json.dumps(corrected),changed_by))
            cur.execute("UPDATE academic_documents SET extraction_status='Confirmed' WHERE document_id=(SELECT document_id FROM extracted_academic_records WHERE record_id=%s)",(record_id,))
        cn.commit()
    except Exception:
        cn.rollback()
        raise
    finally: cn.close()
    return corrected['percentage']


def assess_and_save(applicant_id):
    rows = get_current_records(applicant_id)
    confirmed = {}
    for r in rows:
        data=r['confirmed_extraction']
        if r['review_status']=='Confirmed' and data:
            confirmed[r['document_type']] = {**data,'confirmed':True}
    result = assessment(confirmed)
    # A newly uploaded complete Intermediate / Matric sheet must be reviewed
    # before it can be used to grant or retain CBT permission.
    pending_critical = [r['document_type'] for r in rows
                        if r['review_status'] != 'Confirmed' and
                        r['document_type'] in ('matric', 'intermediate_complete')]
    if pending_critical:
        result.update(
            academic_eligibility_status='Information Incomplete – Review or Re-upload Required',
            cbt_eligibility_status='Blocked',
            assessment_remarks='Pending confirmation of: ' + ', '.join(pending_critical)
        )
    cn = get_connection()
    if cn is None: raise RuntimeError('MySQL connection failed')
    try:
        with cn.cursor() as cur:
            cur.execute('''INSERT INTO eligibility_assessments
                (applicant_id,matric_percentage,intermediate_percentage,first_year_percentage,
                 result_awaiting_status,academic_eligibility_status,cbt_eligibility_status,
                 cbt_result,final_admission_decision,assessment_remarks)
                 VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)''',(
                 applicant_id,result['matric_percentage'],result['intermediate_percentage'],
                 result['first_year_percentage'],result['result_awaiting_status'],
                 result['academic_eligibility_status'],result['cbt_eligibility_status'],
                 result['cbt_result'],result['final_admission_decision'],result['assessment_remarks']))
            cur.execute('UPDATE applicants SET application_status=%s WHERE applicant_id=%s',
                        (result['academic_eligibility_status'],applicant_id))
        cn.commit()
    finally: cn.close()
    return result


def cbt_permission_status(student_id):
    """Check latest recorded assessment, never grant from an unconfirmed OCR value."""
    cn = get_connection()
    if cn is None: raise RuntimeError('MySQL connection failed')
    try:
        with cn.cursor() as cur:
            cur.execute('''SELECT academic_eligibility_status, cbt_eligibility_status
                FROM eligibility_assessments WHERE applicant_id=%s
                ORDER BY assessment_id DESC LIMIT 1''',(str(student_id),))
            row=cur.fetchone()
        if not row: return False,'No academic eligibility assessment found.'
        return row[1]=='Allowed',f'Academic: {row[0]}; CBT: {row[1]}'
    finally: cn.close()


def get_latest_assessment(applicant_id):
    cn = get_connection()
    if cn is None: raise RuntimeError('MySQL connection failed')
    try:
        with cn.cursor(dictionary=True) as cur:
            cur.execute('''SELECT matric_percentage,intermediate_percentage,first_year_percentage,
                result_awaiting_status,academic_eligibility_status,cbt_eligibility_status,
                cbt_result,final_admission_decision,assessment_remarks
                FROM eligibility_assessments WHERE applicant_id=%s
                ORDER BY assessment_id DESC LIMIT 1''',(applicant_id,))
            row=cur.fetchone()
        if not row: return None
        for key in ('matric_percentage','intermediate_percentage','first_year_percentage'):
            if row[key] is not None: row[key]=float(row[key])
        return row
    finally: cn.close()
