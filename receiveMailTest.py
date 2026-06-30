import imaplib
import email
import threading
import time

# IMAP server credentials
IMAP_SERVER = 'mail.kitchen-guide.co.il'
USERNAME = 'videosend@kitchen-guide.co.il'
PASSWORD = '04K3E8GhMu94'

# Event to signal when an email is received
email_received = threading.Event()
email_subjects = []
lock = threading.Lock()

# Function to process emails
def process_emails():
    global email_subjects

    while True:
        try:
            # Connect to the IMAP server
            mail = imaplib.IMAP4_SSL(IMAP_SERVER)
            mail.login(USERNAME, PASSWORD)

            time.sleep(1)

            while True:
                try:
                    # Select the mailbox you want to retrieve emails from (e.g., 'INBOX')
                    mail.select('INBOX')

                    # Fetch all email IDs in the mailbox
                    status, data = mail.search(None, 'ALL')

                    if status == 'OK':
                        email_ids = data[0].split()

                        gotEmail = False

                        for email_id in email_ids:
                            # Fetch the email data
                            status, email_data = mail.fetch(email_id, '(RFC822)')

                            if status == 'OK':
                                gotEmail = True

                                raw_email = email_data[0][1]
                                msg = email.message_from_bytes(raw_email)

                                # Extract the subject of the email
                                email_subject = msg['Subject']
                                # Perform your desired action here

                                email_subjects.append(email_subject)

                                # Mark the email for deletion
                                mail.store(email_id, '+FLAGS', '\\Deleted')

                        if gotEmail:
                            # Permanently delete the marked emails
                            mail.expunge()

                            # Signal that an email is processed
                            email_received.set()

                            # Wait for the main loop to resume
                            email_received.wait()

                    # Wait for 10 seconds before checking again
                    time.sleep(10)

                except imaplib.IMAP4.abort as e:
                    print('Server shutting down. Retrying in 10 seconds...')
                    time.sleep(10)
                    continue

        except KeyboardInterrupt:
            # Close the connection on keyboard interrupt
            mail.close()
            mail.logout()
            break

# Create a thread to process emails
email_thread = threading.Thread(target=process_emails)
email_thread.start()

# Main loop
while True:
    # Perform other tasks in the main loop

    # Check if the email_received event is set
    if email_received.is_set():
        print('Start Process emails')

        # Perform your desired action here after receiving an email
        for subject in email_subjects:
            # print(f"Email subject received in main loop: {subject}")
            # Perform additional processing with the subject as needed

            # Find the index of the underscore character
            underscore_index = subject.index('_')

            # Extract the number after the underscore
            ID = subject[underscore_index + 1:].split()[0]
            print(f"Object ID received from email: {ID}")

        # simulate doing some work
        time.sleep(0.5)

        email_subjects.clear()

        print('End Process emails')
        # Clear the event to allow processing of new emails
        email_received.clear()

    # Continue with other tasks in the main loop
    # print('Doing job in the main loop')
    # time.sleep(2)
    # ...
