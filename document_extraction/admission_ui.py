
"""Streamlit demo UI. NOT authenticated: deploy only in a trusted local environment."""
from pathlib import Path
from uuid import uuid4
import json
import streamlit as st
from admission_db import (
    initialize_tables,register_applicant,save_uploaded_document,
    get_current_records,confirm_record,assess_and_save,get_latest_assessment
)
from ocr_extraction import analyze_document
from image_preprocessing import load_pages, ALLOWED, MAX_BYTES
from cbt_evaluation import (initialize_evaluation_tables, get_assigned_id, get_questions,
                            get_attempt, start_attempt, submit_attempt, get_remaining_seconds,
                            get_section_report, save_section_report_files)

BASE_DIR=Path(__file__).resolve().parent
PRIVATE_DIR=BASE_DIR/'private_academic_uploads'
TYPES={'Matriculation':'matric','Intermediate (Complete)':'intermediate_complete',
       'Intermediate First Year (Result Awaiting)':'first_year'}

# Widget reset counters are UI-only; they never change stored student documents.
if 'amis_upload_generation' not in st.session_state:
    st.session_state['amis_upload_generation'] = 0
if 'amis_active_document_kind' not in st.session_state:
    st.session_state['amis_active_document_kind'] = None
if 'amis_notification' not in st.session_state:
    st.session_state['amis_notification'] = None


def clear_current_upload():
    """Reset current file widget, not any database document."""
    st.session_state['amis_upload_generation'] += 1


def clean_for_comparison(value):
    import re
    return re.sub(r'[^A-Z]', '', str(value or '').upper())


def reset_review_widgets():
    """Clear temporary edits when changing applicants."""
    prefixes = ('name_', 'father_', 'roll_', 'reg_', 'board_',
                'year_', 'obt_', 'total_', 'status_')
    for key in list(st.session_state):
        if key.startswith(prefixes):
            del st.session_state[key]



st.set_page_config(page_title='AMIS | Academic Document Screening',layout='wide')
st.title('AMIS · Academic Document Screening')
st.caption('Demo: OCR → review & correction → academic eligibility → CBT permission')

try:
    initialize_tables()
except Exception as error:
    st.error(f'Database initialization failed: {error}')
    st.stop()

with st.sidebar:
    st.subheader('Applicant')
    applicant_id=st.text_input('Applicant / Student ID',placeholder='e.g. STU-101').strip()
    full_name=st.text_input('Full name').strip()
    if st.button('Register / Load Applicant'):
        try:
            register_applicant(applicant_id,full_name)
            previous_active = st.session_state.get('active_applicant')
            st.session_state['active_applicant'] = applicant_id
            st.session_state['amis_active_name'] = full_name
            if previous_active != applicant_id:
                # New applicant: no previous applicant's selected upload or type.
                st.session_state['amis_upload_generation'] += 1
                st.session_state['amis_active_document_kind'] = None
                st.session_state['amis_selected_type'] = 'Matriculation'
                reset_review_widgets()
            st.success('Applicant record ready.')
        except Exception as error:
            st.error(str(error))
    active=st.session_state.get('active_applicant')
    if active: st.info(f'Active applicant: {active}')
    if active and (applicant_id != active or full_name != st.session_state.get('amis_active_name')):
        st.warning('Applicant details changed. Click Register / Load Applicant before uploading.')

if not active:
    st.info('Enter an applicant ID and name in the sidebar to start.')
    st.stop()

# Prevent an upload for the previous student when the ID input was changed
# but Register / Load Applicant has not yet been clicked.
if (applicant_id != active
        or full_name != st.session_state.get('amis_active_name')):
    st.stop()

notification = st.session_state.pop('amis_notification', None)
if notification:
    st.success(notification)

upload_tab, review_tab, status_tab=st.tabs(['1 · Upload & OCR','2 · Review extraction','3 · Eligibility & CBT'])

with upload_tab:
    st.subheader('Upload a marksheet')
    kind_label = st.selectbox(
        'Select Marksheet Type',
        list(TYPES),
        key='amis_selected_type',
        on_change=clear_current_upload,
    )
    kind = TYPES[kind_label]
    st.session_state['amis_active_document_kind'] = kind
    # The upload widget is recreated when the applicant OR the type changes.
    # Never assign to a file_uploader's session-state key directly.
    uploader_key = (
        f"amis_upload_{active}_{kind}_"
        f"{st.session_state['amis_upload_generation']}"
    )
    uploaded = st.file_uploader(
        'Upload JPG, JPEG, PNG or PDF (up to 10 MB)',
        type=['jpg', 'jpeg', 'png', 'pdf'],
        accept_multiple_files=False,
        key=uploader_key,
    )
    if uploaded:
        data=uploaded.getvalue()
        st.write('Selected:',uploaded.name,f'({len(data)/1024:.0f} KB)')
        try:
            pages=load_pages(uploaded.name,data)
            import cv2
            st.image(cv2.cvtColor(pages[0][0],cv2.COLOR_BGR2RGB),caption='First page preview',width=500)
        except Exception as error:
            st.error(f'Upload validation: {error}')
            pages=None
        if pages and st.button('Extract and save document',type='primary'):
            saved_path=None
            try:
                result=analyze_document(uploaded.name,data,kind)
                detected = result.get('detected_document_type')
                # Detect obvious mismatch; never reclassify the file silently.
                if (detected in ('matric', 'intermediate_complete')
                        and kind in ('matric', 'intermediate_complete')
                        and detected != kind):
                    raise ValueError(
                        f'Possible wrong document: selected {kind}, OCR suggests '
                        f'{detected}. Choose the correct type and re-upload.'
                    )
                recognized_name = result.get('student_name')
                if (recognized_name and clean_for_comparison(recognized_name)
                        != clean_for_comparison(full_name)):
                    st.warning('OCR student name differs from sidebar applicant name. '
                               'Please verify the document in Review Extraction.')
                PRIVATE_DIR.mkdir(parents=True,exist_ok=True)
                # Never trust user filenames to determine storage locations.
                suffix='.'+uploaded.name.rsplit('.',1)[-1].lower()
                saved_path=PRIVATE_DIR/f'{uuid4().hex}{suffix}'
                saved_path.write_bytes(data)
                document_id=save_uploaded_document(active,kind,str(saved_path),result)
                assess_and_save(active)  # Revoke any stale eligibility until new record is confirmed.
                st.session_state['amis_upload_generation'] += 1
                st.session_state['amis_notification'] = (
                    f'Document {document_id} saved under applicant {active}. '
                    'Review the fields in Tab 2.'
                )
                st.rerun()
            except Exception as error:
                if saved_path and saved_path.exists(): saved_path.unlink()
                st.error(f'Extraction failed: {error}')

with review_tab:
    st.subheader('Review and correct OCR fields')
    try:
        docs=get_current_records(active)
    except Exception as error:
        st.error(str(error)); docs=[]
    if not docs: st.info('Upload a marksheet first.')
    for doc in docs:
        with st.expander(f"{doc['document_type']} · document {doc['document_id']} · {doc['review_status']}",expanded=doc['review_status']!='Confirmed'):
            raw=doc['raw_extraction'] or {}
            values=doc['confirmed_extraction'] or raw
            st.caption('OCR is a suggestion. Check the actual marksheet before confirming.')
            # Existing database records contain their original OCR snapshot.
            # Changing OCR Python code does not retroactively recompute them.
            if doc['review_status'] != 'Confirmed':
                st.caption('This is a saved OCR snapshot. You can re-run extraction '
                           'using the latest code without uploading the document again.')
                if st.button('Re-run OCR on this saved document',
                             key=f"reextract_{active}_{doc['record_id']}"):
                    try:
                        stored_path = Path(doc['file_path'])
                        if not stored_path.is_file():
                            st.error('Saved document file is missing. Re-upload the original marksheet.')
                        else:
                            with st.spinner('Reading saved document and running OCR...'):
                                fresh = analyze_document(stored_path.name,
                                                         stored_path.read_bytes(),
                                                         doc['document_type'])
                                detected = fresh.get('detected_document_type')
                                if (detected in ('matric','intermediate_complete')
                                        and doc['document_type'] in ('matric','intermediate_complete')
                                        and detected != doc['document_type']):
                                    raise ValueError('OCR suggests a different document type. '
                                                     'Check the original before replacing this record.')
                                new_id = save_uploaded_document(active,
                                                               doc['document_type'],
                                                               str(stored_path), fresh)
                                assess_and_save(active)
                            st.session_state['amis_notification'] = (
                                f'New OCR result saved as document {new_id}; review its fields.')
                            reset_review_widgets()
                            st.rerun()
                    except Exception as error:
                        st.error(f'Re-extraction failed: {error}')
            actual_document_name = values.get('student_name') or ''
            if (actual_document_name and clean_for_comparison(actual_document_name)
                    != clean_for_comparison(full_name)):
                st.warning('Extracted student name differs from active applicant. '
                           'Check the source document before confirming.')
            with st.form(f"review_{active}_{doc['record_id']}"):
                a,b=st.columns(2)
                with a:
                    name=st.text_input('Student full name',value=str(values.get('student_name') or ''),key=f"name_{active}_{doc['record_id']}")
                    father=st.text_input("Father's name (optional)",value=str(values.get('father_name') or ''),key=f"father_{active}_{doc['record_id']}")
                    roll=st.text_input('Roll number',value=str(values.get('roll_number') or ''),key=f"roll_{active}_{doc['record_id']}")
                    reg=st.text_input('Registration number (optional)',value=str(values.get('registration_number') or ''),key=f"reg_{active}_{doc['record_id']}")
                with b:
                    board=st.text_input('Examination board',value=str(values.get('board_name') or ''),key=f"board_{active}_{doc['record_id']}")
                    year=st.text_input('Examination year',value=str(values.get('examination_year') or ''),key=f"year_{active}_{doc['record_id']}")
                    obtained=st.text_input('Obtained marks',value=str(values.get('obtained_marks') if values.get('obtained_marks') is not None else ''),key=f"obt_{active}_{doc['record_id']}")
                    total=st.text_input('Total marks',value=str(values.get('total_marks') if values.get('total_marks') is not None else ''),key=f"total_{active}_{doc['record_id']}")
                status=st.text_input('Result status',value=str(values.get('result_status') or ''),key=f"status_{active}_{doc['record_id']}")
                st.caption(f"OCR confidence: {raw.get('ocr_confidence','unknown')} | Quality: {doc['document_quality_status']}")
                submit=st.form_submit_button('Confirm reviewed fields')
                if submit:
                    if not name.strip() or not roll.strip() or not board.strip() or not year.strip():
                        st.error('Student name, roll number, examination board and year are required.')
                    else:
                        corrected={'student_name':name.strip(),'father_name':father.strip() or None,
                                   'roll_number':roll.strip(),'registration_number':reg.strip() or None,
                                   'board_name':board.strip(),'examination_year':year.strip(),
                                   'obtained_marks':obtained,'total_marks':total,
                                   'result_status':status.strip(),'document_type':doc['document_type']}
                        try:
                            pct=confirm_record(active,doc['record_id'],corrected,changed_by=active)
                            assess_and_save(active)
                            st.session_state['amis_notification'] = (
                                f'Document confirmed; percentage {pct:.2f}%. '
                                'Open Tab 3 for eligibility.'
                            )
                            st.rerun()
                        except Exception as error:
                            st.error(f'Confirmation failed: {error}')
            with st.expander('OCR raw text (private; for debugging)'):
                st.text((raw.get('raw_text') or '')[:7000])

with status_tab:
    st.subheader('Academic eligibility assessment')
    if st.button('Reassess eligibility'):
        try: assess_and_save(active)
        except Exception as error: st.error(str(error))
    try:
        result=get_latest_assessment(active)
        if result is None:
            result=assess_and_save(active)
        st.write('**Academic eligibility:**',result['academic_eligibility_status'])
        st.write('**CBT eligibility:**',result['cbt_eligibility_status'])
        # The evaluation section below displays the authoritative CBT attempt result.
        # Eligibility snapshots may still say 'Not Taken' after a completed attempt.
        st.write('**CBT result (eligibility snapshot):**',result['cbt_result'])
        st.write('**Final admission decision:**',result['final_admission_decision'])
        st.write('**Matric percentage:**',result['matric_percentage'])
        st.write('**Intermediate completed percentage:**',result['intermediate_percentage'])
        st.write('**Intermediate first-year percentage:**',result['first_year_percentage'])
        st.info(result['assessment_remarks'])
        st.divider()
        st.subheader('Student CBT · Generate, Attempt & Evaluate')
        # The UI enforces the existing latest academic eligibility decision.
        allowed = result['cbt_eligibility_status'] == 'Allowed'
        if not allowed:
            st.warning('CBT is locked until the academic documents are confirmed and eligibility is Allowed.')
        else:
            initialize_evaluation_tables()
            cbt_id = get_assigned_id(active)
            if cbt_id is None:
                st.info('This applicant is eligible, but has not been assigned a CBT yet.')
                if st.button('Generate CBT for this applicant', key=f'generate_{active}'):
                    from app import generate_cbt_for_student
                    with st.spinner('Generating and saving the CBT using Gemini. This may take some time...'):
                        new_id = generate_cbt_for_student(active)
                    if new_id is None:
                        st.error('CBT generation did not succeed. Check the terminal log and Gemini/API setup.')
                    else:
                        st.success(f'CBT {new_id} assigned to applicant {active}.')
                        st.rerun()
            else:
                st.success(f'CBT #{cbt_id} is assigned to applicant {active}.')
                attempt = get_attempt(active,cbt_id)
                if attempt and attempt['status']=='Submitted':
                    st.metric('CBT score', f"{attempt['percentage']}%")
                    st.write('**Correct answers:**',f"{attempt['correct_count']} / {attempt['total_questions']}")
                    st.write('**CBT evaluation:**', attempt['result'])
                    st.caption('Pass threshold: 60%. Final admission decision remains subject to administrative approval.')

                    # Reporting is READ-ONLY: use saved responses and the original questions.
                    # Nothing is regraded, and no eligibility/CBT records are modified.
                    section_report = get_section_report(active, cbt_id)
                    st.subheader('CBT section-wise evaluation')
                    st.dataframe(section_report['sections'], use_container_width=True,
                                 hide_index=True, column_config={
                                     'section': st.column_config.TextColumn('Section / Subject'),
                                     'total': st.column_config.NumberColumn('Total'),
                                     'correct': st.column_config.NumberColumn('Correct'),
                                     'wrong': st.column_config.NumberColumn('Wrong'),
                                     'unanswered': st.column_config.NumberColumn('Unanswered'),
                                     'percentage': st.column_config.NumberColumn('Score (%)', format='%.2f'),
                                 })
                    total_counts = section_report['overall']
                    a, b, c = st.columns(3)
                    a.metric('Correct', total_counts['correct'])
                    b.metric('Wrong', total_counts['wrong'])
                    c.metric('Unanswered', total_counts['unanswered'])
                    # Reports persist locally for FYP demonstration and download.
                    saved_reports = save_section_report_files(section_report, BASE_DIR)
                    st.caption(f"Report folder: cbt_reports/{str(active).replace('/', '_')}/")
                    dl_columns = st.columns(len(saved_reports))
                    for pos, (extension, file_path) in enumerate(saved_reports.items()):
                        media = {'pdf': 'application/pdf', 'csv': 'text/csv',
                                 'json': 'application/json'}[extension]
                        with dl_columns[pos]:
                            st.download_button(f'Download {extension.upper()} report',
                                               data=file_path.read_bytes(),
                                               file_name=file_path.name, mime=media,
                                               key=f'cbt_report_{active}_{cbt_id}_{extension}')
                elif attempt is None:
                    st.caption('Student attempt starts only when you click Start CBT. One attempt per applicant.')
                    if st.button('Start CBT',key=f'start_{active}_{cbt_id}'):
                        start_attempt(active,cbt_id)
                        st.rerun()
                else:
                    st.warning('CBT attempt in progress. Answers are saved only when you submit the test.')
                    st.caption(f"Started: {attempt['started_at']} | Time limit is read from the assigned CBT.")

                    # Refresh only the timer, leaving the answer form untouched.
                    @st.fragment(run_every='1s')
                    def show_cbt_timer(student_id, assigned_cbt_id):
                        remaining = get_remaining_seconds(student_id, assigned_cbt_id)
                        hours, remainder = divmod(remaining, 3600)
                        minutes, seconds = divmod(remainder, 60)
                        display_time = (f'{hours:02d}:{minutes:02d}:{seconds:02d}'
                                        if hours else f'{minutes:02d}:{seconds:02d}')
                        if remaining == 0:
                            st.error('Time Remaining: 00:00 — Time expired. Late answers cannot be submitted.')
                        elif remaining <= 300:
                            st.warning(f'⏳ Time Remaining: {display_time}')
                        else:
                            st.info(f'⏱️ Time Remaining: {display_time}')

                    # Keep the live timer visible while scrolling through the CBT.
                    # This is presentation-only; the timer, attempt and grading stay unchanged.
                    st.markdown("""
                    <style>
                    .st-key-amis_sticky_cbt_timer {
                        position: sticky !important;
                        top: 3.5rem;
                        z-index: 1000;
                        padding: 0.45rem 0 0.35rem;
                        background: var(--background-color, #ffffff);
                        border-bottom: 1px solid rgba(128, 128, 128, 0.18);
                    }
                    .st-key-amis_sticky_cbt_timer [data-testid="stAlert"] {
                        margin-bottom: 0;
                    }
                    </style>
                    """, unsafe_allow_html=True)
                    with st.container(key='amis_sticky_cbt_timer'):
                        show_cbt_timer(active, cbt_id)
                    questions=get_questions(active,cbt_id)
                    with st.form(f'cbt_answers_{active}_{cbt_id}'):
                        answers={}
                        for idx,q in enumerate(questions,1):
                            st.markdown(f"**Q{idx}. [{q['subject']}] {q['question_text']}**")
                            choice=st.radio('Choose one answer',
                              options=['Unanswered','A','B','C','D'],
                              format_func=lambda opt, question=q: {
                                'Unanswered':'Unanswered',
                                'A':f"A. {question['option_a']}",
                                'B':f"B. {question['option_b']}",
                                'C':f"C. {question['option_c']}",
                                'D':f"D. {question['option_d']}"}[opt],
                              key=f"answer_{active}_{cbt_id}_{q['question_id']}",
                              label_visibility='collapsed')
                            if choice!='Unanswered': answers[int(q['question_id'])]=choice
                        submitted=st.form_submit_button('Submit CBT & Evaluate',type='primary')
                    if submitted:
                        report=submit_attempt(active,cbt_id,answers)
                        st.success(f"CBT submitted. Result: {report['result']} ({report['percentage']}%).")
                        st.rerun()

        st.download_button('Download eligibility report (JSON)',data=json.dumps({'applicant_id':active,**result},indent=2),
                           file_name=f'eligibility_{active.replace("/","_")}.json',mime='application/json')
    except Exception as error:
        st.error(f'Assessment failed: {error}')






